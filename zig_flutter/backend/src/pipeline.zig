//! PitchVision Studio V4 Concurrent Pipeline in Zig (ReleaseFast + @Vector SIMD + OpenVINO GPU+NPU).
const std = @import("std");
const c = std.c;
extern "c" fn snprintf(buf: [*]u8, n: usize, fmt: [*:0]const u8, ...) c_int;
const ov = @import("ov_c_api.zig");
const vid = @import("win32_video.zig");
const mc = @import("math_core.zig");
const tc = @import("team_classifier.zig");

const HANDLE = ?*anyopaque;
const CRITICAL_SECTION = extern struct {
    opaque_data: [5]usize = .{ 0, 0, 0, 0, 0 },
};

extern "kernel32" fn QueryPerformanceCounter(lpPerformanceCount: *i64) callconv(.winapi) i32;
extern "kernel32" fn QueryPerformanceFrequency(lpFrequency: *i64) callconv(.winapi) i32;
extern "kernel32" fn InitializeCriticalSection(cs: *CRITICAL_SECTION) callconv(.winapi) void;
extern "kernel32" fn EnterCriticalSection(cs: *CRITICAL_SECTION) callconv(.winapi) void;
extern "kernel32" fn LeaveCriticalSection(cs: *CRITICAL_SECTION) callconv(.winapi) void;
extern "kernel32" fn DeleteCriticalSection(cs: *CRITICAL_SECTION) callconv(.winapi) void;
extern "kernel32" fn CreateThread(sa: ?*anyopaque, stack_sz: usize, start: *const fn (?*anyopaque) callconv(.winapi) u32, param: ?*anyopaque, flags: u32, tid: ?*u32) callconv(.winapi) HANDLE;
extern "kernel32" fn WaitForSingleObject(h: HANDLE, ms: u32) callconv(.winapi) u32;
extern "kernel32" fn CloseHandle(h: HANDLE) callconv(.winapi) i32;
extern "kernel32" fn Sleep(ms: u32) callconv(.winapi) void;

pub fn nowSec() f64 {
    var cnt: i64 = 0;
    var freq: i64 = 1;
    _ = QueryPerformanceCounter(&cnt);
    _ = QueryPerformanceFrequency(&freq);
    return @as(f64, @floatFromInt(cnt)) / @as(f64, @floatFromInt(freq));
}

pub fn roundN(v: f64, comptime decimals: comptime_int) f64 {
    const f = comptime std.math.pow(f64, 10.0, decimals);
    return @round(v * f) / f;
}

pub const Kpt = struct { x: f32 = 0, y: f32 = 0, conf: f32 = 0, valid: bool = false };
pub const MAX_KPTS = 40;
pub const FrameKpts = [MAX_KPTS]Kpt; // indexed 1..39

pub const Box5 = struct {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    conf: f64,
    team: u8 = 'P', // 'A', 'B', 'R'(REF), 'P'
};

fn teamStr(tm: u8) []const u8 {
    return switch (tm) {
        'A' => "A",
        'B' => "B",
        'R' => "REF",
        else => "P",
    };
}

pub const BoxList = struct {
    items: [48]Box5 = undefined,
    len: usize = 0,

    pub fn push(self: *BoxList, b: Box5) void {
        if (self.len < 48) {
            self.items[self.len] = b;
            self.len += 1;
        }
    }
};

const QueueItem = struct {
    frame_idx: usize,
    data: []u8,
};

const FrameQueue = struct {
    cs: CRITICAL_SECTION = .{},
    buf: [24]QueueItem = undefined,
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,
    closed: bool = false,

    pub fn init(self: *FrameQueue) void {
        InitializeCriticalSection(&self.cs);
    }
    pub fn deinit(self: *FrameQueue) void {
        DeleteCriticalSection(&self.cs);
    }
    pub fn push(self: *FrameQueue, item: QueueItem) void {
        while (true) {
            EnterCriticalSection(&self.cs);
            if (self.count < self.buf.len) {
                self.buf[self.tail] = item;
                self.tail = (self.tail + 1) % self.buf.len;
                self.count += 1;
                LeaveCriticalSection(&self.cs);
                return;
            }
            const cl = self.closed;
            LeaveCriticalSection(&self.cs);
            if (cl) return;
            Sleep(1);
        }
    }
    pub fn pop(self: *FrameQueue) ?QueueItem {
        while (true) {
            EnterCriticalSection(&self.cs);
            if (self.count > 0) {
                const it = self.buf[self.head];
                self.head = (self.head + 1) % self.buf.len;
                self.count -= 1;
                LeaveCriticalSection(&self.cs);
                return it;
            }
            const cl = self.closed;
            LeaveCriticalSection(&self.cs);
            if (cl) return null;
            Sleep(1);
        }
    }
    pub fn close(self: *FrameQueue) void {
        EnterCriticalSection(&self.cs);
        self.closed = true;
        LeaveCriticalSection(&self.cs);
    }
};

const StatsRec = struct {
    cs: CRITICAL_SECTION = .{},
    lat_sum: f64 = 0.0,
    lat_cnt: usize = 0,
    min_sub: f64 = 1e30,
    max_done: f64 = 0.0,
    pub fn init(self: *StatsRec) void { InitializeCriticalSection(&self.cs); }
    pub fn deinit(self: *StatsRec) void { DeleteCriticalSection(&self.cs); }
    pub fn record(self: *StatsRec, sub_t: f64, done_t: f64) void {
        EnterCriticalSection(&self.cs);
        self.lat_sum += (done_t - sub_t);
        self.lat_cnt += 1;
        if (sub_t < self.min_sub) self.min_sub = sub_t;
        if (done_t > self.max_done) self.max_done = done_t;
        LeaveCriticalSection(&self.cs);
    }
};

pub const PitchModel = struct {
    api: *ov.Api,
    engines: [2]ov.Engine = undefined,
    n_engines: usize = 0,
    img_w: usize = 512,
    img_h: usize = 288,
    num_kpts: usize = 33,
    is_raw_simcc: bool = false,
    bins_x: usize = 0,
    bins_y: usize = 0,

    pub fn load(api: *ov.Api, core: *ov.OvCore, xml_z: [*:0]const u8) !PitchModel {
        const res = try ov.readModelU8BgrPpp(api, core, xml_z);
        defer api.ov_model_free(res.model);
        var pm = PitchModel{ .api = api, .img_w = res.w, .img_h = res.h };
        pm.n_engines = try ov.compileDualEngines(api, core, res.model, &pm.engines);
        const primary = pm.engines[0].compiled;
        var n_out: usize = 0;
        try api.check(api.ov_compiled_model_outputs_size(primary, &n_out), "outputs_size");
        pm.is_raw_simcc = (n_out == 3);

        var p0: ?*ov.OvConstPort = null;
        try api.check(api.ov_compiled_model_output_by_index(primary, 0, &p0), "out0");
        var s0 = ov.OvShape{ .rank = 0, .dims = null };
        _ = api.ov_const_port_get_shape(p0.?, &s0);
        api.ov_output_const_port_free(p0.?);
        if (s0.rank >= 2 and s0.dims != null) {
            pm.num_kpts = @intCast(s0.dims.?[1]);
            if (pm.is_raw_simcc) pm.bins_x = @intCast(s0.dims.?[@intCast(s0.rank - 1)]);
        }
        api.ov_shape_free(&s0);
        if (pm.is_raw_simcc) {
            var p1: ?*ov.OvConstPort = null;
            try api.check(api.ov_compiled_model_output_by_index(primary, 1, &p1), "out1");
            var s1 = ov.OvShape{ .rank = 0, .dims = null };
            _ = api.ov_const_port_get_shape(p1.?, &s1);
            api.ov_output_const_port_free(p1.?);
            if (s1.rank >= 1 and s1.dims != null) pm.bins_y = @intCast(s1.dims.?[@intCast(s1.rank - 1)]);
            api.ov_shape_free(&s1);
        }
        _ = c.printf("[Zig PitchModel] Loaded %s (%zux%zu, kpts=%zu, engines=%zu, simcc=%d)\n", xml_z, pm.img_w, pm.img_h, pm.num_kpts, pm.n_engines, @as(i32, if (pm.is_raw_simcc) 1 else 0));
        return pm;
    }
};

pub const PlayerModel = struct {
    api: *ov.Api,
    engines: [2]ov.Engine = undefined,
    n_engines: usize = 0,
    img_w: usize = 960,
    img_h: usize = 544,
    logit_thresh: f32 = 0.0,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn load(api: *ov.Api, core: *ov.OvCore, xml_z: [*:0]const u8, short_name: []const u8) !PlayerModel {
        const res = try ov.readModelU8BgrPpp(api, core, xml_z);
        defer api.ov_model_free(res.model);
        const p: f32 = 0.35;
        var pm = PlayerModel{
            .api = api,
            .img_w = res.w,
            .img_h = res.h,
            .logit_thresh = @log(p / (1.0 - p)),
        };
        const nl = @min(short_name.len, pm.name_buf.len - 1);
        @memcpy(pm.name_buf[0..nl], short_name[0..nl]);
        pm.name_buf[nl] = 0;
        pm.name_len = nl;
        pm.n_engines = try ov.compileDualEngines(api, core, res.model, &pm.engines);
        _ = c.printf("[Zig PlayerModel] Loaded %s (%zux%zu, engines=%zu)\n", xml_z, pm.img_w, pm.img_h, pm.n_engines);
        return pm;
    }
};

fn decodePitchReq(pm: *const PitchModel, req: *ov.OvInferRequest, w: usize, h: usize) FrameKpts {
    var out = std.mem.zeroes(FrameKpts);
    const wf: f32 = @floatFromInt(w);
    const hf: f32 = @floatFromInt(h);
    const api = pm.api;

    if (pm.is_raw_simcc) {
        var tx: ?*ov.OvTensor = null;
        var ty: ?*ov.OvTensor = null;
        var tv: ?*ov.OvTensor = null;
        _ = api.ov_infer_request_get_output_tensor_by_index(req, 0, &tx);
        _ = api.ov_infer_request_get_output_tensor_by_index(req, 1, &ty);
        _ = api.ov_infer_request_get_output_tensor_by_index(req, 2, &tv);
        defer api.ov_tensor_free(tx.?);
        defer api.ov_tensor_free(ty.?);
        defer api.ov_tensor_free(tv.?);

        var px_p: ?*anyopaque = null;
        var py_p: ?*anyopaque = null;
        var pv_p: ?*anyopaque = null;
        _ = api.ov_tensor_data(tx.?, &px_p);
        _ = api.ov_tensor_data(ty.?, &py_p);
        _ = api.ov_tensor_data(tv.?, &pv_p);
        const lx: [*]const f32 = @ptrCast(@alignCast(px_p.?));
        const ly: [*]const f32 = @ptrCast(@alignCast(py_p.?));
        const vl: [*]const f32 = @ptrCast(@alignCast(pv_p.?));
        const inv_tau: f32 = 1.0 / 0.09;

        for (0..@min(pm.num_kpts, 39)) |i| {
            const logit = std.math.clamp(vl[i], -40.0, 40.0);
            const prob = 1.0 / (1.0 + @exp(-logit));
            if (prob < 0.35) continue;
            const nx = mc.localExp1dSimd(lx[i * pm.bins_x .. (i + 1) * pm.bins_x], inv_tau, 16);
            const ny = mc.localExp1dSimd(ly[i * pm.bins_y .. (i + 1) * pm.bins_y], inv_tau, 16);
            out[i + 1] = .{
                .x = std.math.clamp(nx * wf, 0.0, wf - 1.0),
                .y = std.math.clamp(ny * hf, 0.0, hf - 1.0),
                .conf = prob,
                .valid = true,
            };
        }
    } else {
        var tc0: ?*ov.OvTensor = null;
        var tv: ?*ov.OvTensor = null;
        _ = api.ov_infer_request_get_output_tensor_by_index(req, 0, &tc0);
        _ = api.ov_infer_request_get_output_tensor_by_index(req, 1, &tv);
        defer api.ov_tensor_free(tc0.?);
        defer api.ov_tensor_free(tv.?);
        var pc_p: ?*anyopaque = null;
        var pv_p: ?*anyopaque = null;
        _ = api.ov_tensor_data(tc0.?, &pc_p);
        _ = api.ov_tensor_data(tv.?, &pv_p);
        const coords: [*]const f32 = @ptrCast(@alignCast(pc_p.?));
        const vl: [*]const f32 = @ptrCast(@alignCast(pv_p.?));
        for (0..@min(pm.num_kpts, 39)) |i| {
            const logit = std.math.clamp(vl[i], -40.0, 40.0);
            const prob = 1.0 / (1.0 + @exp(-logit));
            if (prob < 0.35) continue;
            out[i + 1] = .{
                .x = std.math.clamp(coords[i * 2] * wf, 0.0, wf - 1.0),
                .y = std.math.clamp(coords[i * 2 + 1] * hf, 0.0, hf - 1.0),
                .conf = prob,
                .valid = true,
            };
        }
    }
    return out;
}

fn decodePlayerReq(pm: *const PlayerModel, req: *ov.OvInferRequest) BoxList {
    var bl = BoxList{};
    const api = pm.api;
    var tb: ?*ov.OvTensor = null;
    var tl: ?*ov.OvTensor = null;
    _ = api.ov_infer_request_get_output_tensor_by_index(req, 0, &tb);
    _ = api.ov_infer_request_get_output_tensor_by_index(req, 1, &tl);
    defer api.ov_tensor_free(tb.?);
    defer api.ov_tensor_free(tl.?);

    var pb_p: ?*anyopaque = null;
    var pl_p: ?*anyopaque = null;
    var lbytes: usize = 0;
    _ = api.ov_tensor_data(tb.?, &pb_p);
    _ = api.ov_tensor_data(tl.?, &pl_p);
    _ = api.ov_tensor_get_byte_size(tl.?, &lbytes);

    const boxes: [*]const f32 = @ptrCast(@alignCast(pb_p.?));
    const logits: [*]const f32 = @ptrCast(@alignCast(pl_p.?));
    const n = lbytes / @sizeOf(f32);

    const Cand = struct { x1: f32, y1: f32, x2: f32, y2: f32, s: f32 };
    var cands: [400]Cand = undefined;
    var cn: usize = 0;
    const fw: f32 = @floatFromInt(pm.img_w);
    const fh: f32 = @floatFromInt(pm.img_h);

    for (0..n) |i| {
        const l = logits[i];
        if (l >= pm.logit_thresh and cn < 400) {
            const s = 1.0 / (1.0 + @exp(-std.math.clamp(l, -20.0, 20.0)));
            cands[cn] = .{
                .x1 = std.math.clamp(boxes[i * 4], 0.0, fw),
                .y1 = std.math.clamp(boxes[i * 4 + 1], 0.0, fh),
                .x2 = std.math.clamp(boxes[i * 4 + 2], 0.0, fw),
                .y2 = std.math.clamp(boxes[i * 4 + 3], 0.0, fh),
                .s = s,
            };
            cn += 1;
        }
    }
    if (cn == 0) return bl;
    std.mem.sort(Cand, cands[0..cn], {}, struct {
        fn lt(_: void, a: Cand, b: Cand) bool { return a.s > b.s; }
    }.lt);

    var sup: [400]bool = std.mem.zeroes([400]bool);
    const inv_w = 1.0 / @as(f64, @floatFromInt(pm.img_w));
    const inv_h = 1.0 / @as(f64, @floatFromInt(pm.img_h));

    for (0..cn) |i| {
        if (bl.len >= 45) break;
        if (sup[i]) continue;
        const ci = cands[i];
        const ai = @max(0.0, ci.x2 - ci.x1) * @max(0.0, ci.y2 - ci.y1);
        for (i + 1..cn) |j| {
            if (sup[j]) continue;
            const cj = cands[j];
            const aj = @max(0.0, cj.x2 - cj.x1) * @max(0.0, cj.y2 - cj.y1);
            const inter = @max(0.0, @min(ci.x2, cj.x2) - @max(ci.x1, cj.x1)) *
                @max(0.0, @min(ci.y2, cj.y2) - @max(ci.y1, cj.y1));
            if (inter / (ai + aj - inter + 1e-7) > 0.55) sup[j] = true;
        }
        if ((ci.x2 - ci.x1) < 2.0 or (ci.y2 - ci.y1) < 4.0) continue;
        bl.push(.{
            .x1 = roundN(ci.x1 * inv_w, 4),
            .y1 = roundN(ci.y1 * inv_h, 4),
            .x2 = roundN(ci.x2 * inv_w, 4),
            .y2 = roundN(ci.y2 * inv_h, 4),
            .conf = roundN(ci.s, 3),
        });
    }
    return bl;
}

const PitchWorkerCtx = struct {
    pm: *const PitchModel,
    eng: *const ov.Engine,
    q: *FrameQueue,
    out_cs: *CRITICAL_SECTION,
    out_seq: []FrameKpts,
    stats: *StatsRec,
    w: usize,
    h: usize,
};

fn pitchWorker(param: ?*anyopaque) callconv(.winapi) u32 {
    const ctx: *PitchWorkerCtx = @ptrCast(@alignCast(param.?));
    const api = ctx.pm.api;
    const n_req = ctx.eng.n_ireq;
    var reqs: [8]*ov.OvInferRequest = undefined;
    for (0..n_req) |i| {
        var r: ?*ov.OvInferRequest = null;
        _ = api.ov_compiled_model_create_infer_request(ctx.eng.compiled, &r);
        reqs[i] = r.?;
    }
    defer for (0..n_req) |i| api.ov_infer_request_free(reqs[i]);

    const Slot = struct { slot: usize, fidx: usize, sub_t: f64 };
    var ring: [8]Slot = undefined;
    var rhead: usize = 0;
    var rtail: usize = 0;
    var rcnt: usize = 0;

    while (ctx.q.pop()) |item| {
        defer c.free(item.data.ptr);
        var slot_idx: usize = rtail;
        if (rcnt == n_req) {
            const done_s = ring[rhead];
            rhead = (rhead + 1) % n_req;
            rcnt -= 1;
            _ = api.ov_infer_request_wait(reqs[done_s.slot]);
            const dt = nowSec();
            const kp = decodePitchReq(ctx.pm, reqs[done_s.slot], ctx.w, ctx.h);
            EnterCriticalSection(ctx.out_cs);
            if (done_s.fidx < ctx.out_seq.len) ctx.out_seq[done_s.fidx] = kp;
            LeaveCriticalSection(ctx.out_cs);
            ctx.stats.record(done_s.sub_t, dt);
            slot_idx = done_s.slot;
        }
        var tin: ?*ov.OvTensor = null;
        _ = api.ov_infer_request_get_input_tensor_by_index(reqs[slot_idx], 0, &tin);
        var dst_p: ?*anyopaque = null;
        var cap: usize = 0;
        _ = api.ov_tensor_data(tin.?, &dst_p);
        _ = api.ov_tensor_get_byte_size(tin.?, &cap);
        const dst_u8: [*]u8 = @ptrCast(dst_p.?);
        @memcpy(dst_u8[0..@min(cap, item.data.len)], item.data[0..@min(cap, item.data.len)]);
        api.ov_tensor_free(tin.?);

        const st = nowSec();
        _ = api.ov_infer_request_start_async(reqs[slot_idx]);
        ring[rtail] = .{ .slot = slot_idx, .fidx = item.frame_idx, .sub_t = st };
        rtail = (rtail + 1) % n_req;
        rcnt += 1;
    }

    while (rcnt > 0) {
        const done_s = ring[rhead];
        rhead = (rhead + 1) % n_req;
        rcnt -= 1;
        _ = api.ov_infer_request_wait(reqs[done_s.slot]);
        const dt = nowSec();
        const kp = decodePitchReq(ctx.pm, reqs[done_s.slot], ctx.w, ctx.h);
        EnterCriticalSection(ctx.out_cs);
        if (done_s.fidx < ctx.out_seq.len) ctx.out_seq[done_s.fidx] = kp;
        LeaveCriticalSection(ctx.out_cs);
        ctx.stats.record(done_s.sub_t, dt);
    }
    return 0;
}

const PlayerWorkerCtx = struct {
    pm: *const PlayerModel,
    eng: *const ov.Engine,
    q: *FrameQueue,
    out_cs: *CRITICAL_SECTION,
    out_seq: []BoxList,
    has_kf: []bool,
    stats: *StatsRec,
};

fn playerWorker(param: ?*anyopaque) callconv(.winapi) u32 {
    const ctx: *PlayerWorkerCtx = @ptrCast(@alignCast(param.?));
    const api = ctx.pm.api;
    const n_req = ctx.eng.n_ireq;
    var reqs: [8]*ov.OvInferRequest = undefined;
    for (0..n_req) |i| {
        var r: ?*ov.OvInferRequest = null;
        _ = api.ov_compiled_model_create_infer_request(ctx.eng.compiled, &r);
        reqs[i] = r.?;
    }
    defer for (0..n_req) |i| api.ov_infer_request_free(reqs[i]);

    const Slot = struct { slot: usize, fidx: usize, sub_t: f64 };
    var ring: [8]Slot = undefined;
    var rhead: usize = 0;
    var rtail: usize = 0;
    var rcnt: usize = 0;

    while (ctx.q.pop()) |item| {
        defer c.free(item.data.ptr);
        var slot_idx: usize = rtail;
        if (rcnt == n_req) {
            const done_s = ring[rhead];
            rhead = (rhead + 1) % n_req;
            rcnt -= 1;
            _ = api.ov_infer_request_wait(reqs[done_s.slot]);
            const dt = nowSec();
            const bl = decodePlayerReq(ctx.pm, reqs[done_s.slot]);
            EnterCriticalSection(ctx.out_cs);
            if (done_s.fidx < ctx.out_seq.len) {
                ctx.out_seq[done_s.fidx] = bl;
                ctx.has_kf[done_s.fidx] = true;
            }
            LeaveCriticalSection(ctx.out_cs);
            ctx.stats.record(done_s.sub_t, dt);
            slot_idx = done_s.slot;
        }
        var tin: ?*ov.OvTensor = null;
        _ = api.ov_infer_request_get_input_tensor_by_index(reqs[slot_idx], 0, &tin);
        var dst_p: ?*anyopaque = null;
        var cap: usize = 0;
        _ = api.ov_tensor_data(tin.?, &dst_p);
        _ = api.ov_tensor_get_byte_size(tin.?, &cap);
        const dst_u8: [*]u8 = @ptrCast(dst_p.?);
        @memcpy(dst_u8[0..@min(cap, item.data.len)], item.data[0..@min(cap, item.data.len)]);
        api.ov_tensor_free(tin.?);

        const st = nowSec();
        _ = api.ov_infer_request_start_async(reqs[slot_idx]);
        ring[rtail] = .{ .slot = slot_idx, .fidx = item.frame_idx, .sub_t = st };
        rtail = (rtail + 1) % n_req;
        rcnt += 1;
    }

    while (rcnt > 0) {
        const done_s = ring[rhead];
        rhead = (rhead + 1) % n_req;
        rcnt -= 1;
        _ = api.ov_infer_request_wait(reqs[done_s.slot]);
        const dt = nowSec();
        const bl = decodePlayerReq(ctx.pm, reqs[done_s.slot]);
        EnterCriticalSection(ctx.out_cs);
        if (done_s.fidx < ctx.out_seq.len) {
            ctx.out_seq[done_s.fidx] = bl;
            ctx.has_kf[done_s.fidx] = true;
        }
        LeaveCriticalSection(ctx.out_cs);
        ctx.stats.record(done_s.sub_t, dt);
    }
    return 0;
}

pub const AnalysisSummary = struct {
    elapsed_sec: f64,
    avg_fps: f64,
    ms_per_frame: f64,
    radar_ok_pct: f64,
    jitter_px: f64,
    total_frames: usize,
    tracked_players: usize,
    decode_sec: f64,
    decode_fps: f64,
    decode_ms: f64,
    kp_span: f64,
    kp_fps: f64,
    kp_lat_ms: f64,
    kp_ms: f64,
    pv_frames: usize,
    pv_span: f64,
    pv_fps: f64,
    pv_lat_ms: f64,
    pv_ms: f64,
    stage1_sec: f64,
    post_sec: f64,
    post_ms: f64,
};

fn allocSlice(comptime T: type, n: usize) ![]T {
    const bytes = n * @sizeOf(T);
    const p = c.malloc(if (bytes == 0) 1 else bytes) orelse return error.OutOfMemory;
    const ptr: [*]T = @ptrCast(@alignCast(p));
    return ptr[0..n];
}

fn freeSlice(comptime T: type, s: []T) void {
    c.free(s.ptr);
}

pub fn solveFrameHomography(kp: *const FrameKpts, w: usize, h: usize) ?struct { h_p2i: mc.Mat3, h_i2p: mc.Mat3, inliers: usize, reproj: f64 } {
    const px_scale: f64 = @as(f64, @floatFromInt(@max(w, h))) / 1920.0;
    const thr = 22.0 * px_scale;
    var p_pts: [39]mc.Pt2 = undefined;
    var i_pts: [39]mc.Pt2 = undefined;
    var confs: [39]f64 = undefined;
    var n: usize = 0;

    for (1..34) |kid| {
        const k = kp[kid];
        if (!k.valid or k.conf < 0.45) continue;
        if (mc.pitchCoord33(@intCast(kid))) |pc| {
            p_pts[n] = pc;
            i_pts[n] = .{ .x = k.x, .y = k.y };
            confs[n] = k.conf;
            n += 1;
        }
    }
    if (n < 4) {
        n = 0;
        for (1..34) |kid| {
            const k = kp[kid];
            if (!k.valid or k.conf < 0.35) continue;
            if (mc.pitchCoord33(@intCast(kid))) |pc| {
                p_pts[n] = pc;
                i_pts[n] = .{ .x = k.x, .y = k.y };
                confs[n] = k.conf;
                n += 1;
            }
        }
    }
    if (n < 4 or !mc.isNonCollinear(p_pts[0..n])) return null;

    const min_req: usize = if (n <= 5) 4 else @min(6, @max(4, (n * 35 + 99) / 100));
    var rng: u64 = 42;
    const thr_sq = thr * thr;
    var best_score: f64 = -1e18;
    var best_h: mc.Mat3 = .{};
    var best_mask: [39]bool = std.mem.zeroes([39]bool);
    var best_inl: usize = 0;

    const iters: usize = if (n == 4) 1 else 160;
    for (0..iters) |_| {
        var s: [4]usize = undefined;
        if (n == 4) {
            s = .{ 0, 1, 2, 3 };
        } else {
            for (0..4) |k| {
                while (true) {
                    rng = rng *% 6364136223846793005 +% 1442695040888963407;
                    const idx: usize = @intCast((rng >> 33) % n);
                    var dup = false;
                    for (0..k) |j| {
                        if (s[j] == idx) dup = true;
                    }
                    if (!dup) {
                        s[k] = idx;
                        break;
                    }
                }
            }
        }
        const ss = [4]mc.Pt2{ p_pts[s[0]], p_pts[s[1]], p_pts[s[2]], p_pts[s[3]] };
        const sd = [4]mc.Pt2{ i_pts[s[0]], i_pts[s[1]], i_pts[s[2]], i_pts[s[3]] };
        if (!mc.isNonCollinear(&ss)) continue;
        const ht = mc.solveHomography4pt(&ss, &sd) orelse continue;

        var mask: [39]bool = std.mem.zeroes([39]bool);
        var inl_p: [39]mc.Pt2 = undefined;
        var ni: usize = 0;
        var sc: f64 = 0.0;
        for (0..n) |i| {
            if (ht.project(p_pts[i].x, p_pts[i].y)) |pr| {
                const dx = pr.x - i_pts[i].x;
                const dy = pr.y - i_pts[i].y;
                const d2 = dx * dx + dy * dy;
                if (d2 <= thr_sq) {
                    mask[i] = true;
                    inl_p[ni] = p_pts[i];
                    ni += 1;
                    sc += 1.0 - 0.5 * (d2 / thr_sq);
                }
            }
        }
        if (ni >= min_req and sc > best_score and mc.isNonCollinear(inl_p[0..ni]) and mc.isValidHomography(ht, inl_p[0..ni])) {
            best_score = sc;
            best_h = ht;
            best_mask = mask;
            best_inl = ni;
            if (ni == n and sc > @as(f64, @floatFromInt(n)) * 0.92) break;
        }
    }
    if (best_inl == 0) return null;

    // Huber IRLS refinement (2 passes)
    var pin: [39]mc.Pt2 = undefined;
    var iin: [39]mc.Pt2 = undefined;
    var win: [39]f64 = undefined;
    var pn: usize = 0;
    for (0..n) |i| {
        if (best_mask[i]) {
            pin[pn] = p_pts[i];
            iin[pn] = i_pts[i];
            win[pn] = std.math.pow(f64, std.math.clamp(confs[i], 0.25, 1.0), 1.6);
            pn += 1;
        }
    }
    const delta = @max(4.0, 7.5 * px_scale);
    for (0..2) |_| {
        var wt: [39]f64 = undefined;
        for (0..pn) |i| {
            const pr = best_h.project(pin[i].x, pin[i].y) orelse continue;
            const e = std.math.hypot(pr.x - iin[i].x, pr.y - iin[i].y);
            wt[i] = win[i] * (if (e <= delta) 1.0 else delta / @max(1e-6, e));
        }
        const cand = mc.solveWeightedHomographyDlt(pin[0..pn], iin[0..pn], wt[0..pn]) orelse break;
        if (mc.isValidHomography(cand, pin[0..pn])) best_h = cand else break;
    }

    var esum: f64 = 0.0;
    for (0..pn) |i| {
        const pr = best_h.project(pin[i].x, pin[i].y) orelse return null;
        esum += std.math.hypot(pr.x - iin[i].x, pr.y - iin[i].y);
    }
    const rpx = esum / @as(f64, @floatFromInt(pn));
    if (rpx > @max(26.0 * px_scale, 30.0 * px_scale)) return null;
    const inv = best_h.inverse() orelse return null;
    return .{ .h_p2i = best_h, .h_i2p = inv, .inliers = pn, .reproj = rpx };
}

pub fn runPipeline(
    pitch_model: *const PitchModel,
    player_model: ?*const PlayerModel,
    video_path_u8: []const u8,
    out_json_z: [*:0]const u8,
    out_player_name: []const u8,
) !AnalysisSummary {
    const t0 = nowSec();
    const hdr = try vid.probeHeader(video_path_u8);
    const has_pv = (player_model != null);
    const pv_stride: usize = if (hdr.fps <= 38.0) 2 else 3;
    const max_w: usize = if (has_pv) player_model.?.img_w else 640;
    const max_h: usize = if (has_pv) player_model.?.img_h else 360;

    // Pre-allocate generous frame sequence capacity (auto-expanded if longer)
    const max_frames: usize = @max(hdr.total + 32, 16000);
    const kpts_seq = try allocSlice(FrameKpts, max_frames);
    defer freeSlice(FrameKpts, kpts_seq);
    @memset(std.mem.sliceAsBytes(kpts_seq), 0);

    const pv_seq = try allocSlice(BoxList, max_frames);
    defer freeSlice(BoxList, pv_seq);
    const has_kf = try allocSlice(bool, max_frames);
    defer freeSlice(bool, has_kf);
    @memset(has_kf, false);

    const pts_seq = try allocSlice(f64, max_frames);
    defer freeSlice(f64, pts_seq);

    var pitch_q = FrameQueue{};
    pitch_q.init();
    defer pitch_q.deinit();
    var pitch_out_cs = CRITICAL_SECTION{};
    InitializeCriticalSection(&pitch_out_cs);
    defer DeleteCriticalSection(&pitch_out_cs);
    var pitch_stats = StatsRec{};
    pitch_stats.init();
    defer pitch_stats.deinit();

    var pv_q = FrameQueue{};
    pv_q.init();
    defer pv_q.deinit();
    var pv_out_cs = CRITICAL_SECTION{};
    InitializeCriticalSection(&pv_out_cs);
    defer DeleteCriticalSection(&pv_out_cs);
    var pv_stats = StatsRec{};
    pv_stats.init();
    defer pv_stats.deinit();

    var pitch_ctxs: [2]PitchWorkerCtx = undefined;
    var pv_ctxs: [2]PlayerWorkerCtx = undefined;
    var threads: [4]HANDLE = .{ null, null, null, null };
    var nt: usize = 0;

    const t_s1 = nowSec();
    for (0..pitch_model.n_engines) |i| {
        pitch_ctxs[i] = .{
            .pm = pitch_model,
            .eng = &pitch_model.engines[i],
            .q = &pitch_q,
            .out_cs = &pitch_out_cs,
            .out_seq = kpts_seq,
            .stats = &pitch_stats,
            .w = hdr.w,
            .h = hdr.h,
        };
        threads[nt] = CreateThread(null, 0, pitchWorker, &pitch_ctxs[i], 0, null);
        nt += 1;
    }
    if (has_pv) {
        const pm = player_model.?;
        for (0..pm.n_engines) |i| {
            pv_ctxs[i] = .{
                .pm = pm,
                .eng = &pm.engines[i],
                .q = &pv_q,
                .out_cs = &pv_out_cs,
                .out_seq = pv_seq,
                .has_kf = has_kf,
                .stats = &pv_stats,
            };
            threads[nt] = CreateThread(null, 0, playerWorker, &pv_ctxs[i], 0, null);
            nt += 1;
        }
    }

    var stream = try vid.FfmpegStream.open(video_path_u8, hdr, max_w, max_h);
    defer stream.close();

    const frame_buf = try allocSlice(u8, stream.frame_bytes);
    defer freeSlice(u8, frame_buf);
    const x0s = try allocSlice(usize, @max(pitch_model.img_w, max_w));
    defer freeSlice(usize, x0s);
    const x1s = try allocSlice(usize, @max(pitch_model.img_w, max_w));
    defer freeSlice(usize, x1s);
    const wxs = try allocSlice(u32, @max(pitch_model.img_w, max_w));
    defer freeSlice(u32, wxs);

    const g_step = @max(1, stream.out_w / 320);
    const gw = (stream.out_w + g_step - 1) / g_step;
    const gh = (stream.out_h + g_step - 1) / g_step;
    const prev_g = try allocSlice(u8, gw * gh);
    defer freeSlice(u8, prev_g);
    const curr_g = try allocSlice(u8, gw * gh);
    defer freeSlice(u8, curr_g);

    // Keep lightweight jersey color samples per keyframe (up to 6,400 keyframes -> only ~6MB!)
    const KF_FEAT_CAP = 6400;
    const kf_labs = try allocSlice([48]tc.Lab3, KF_FEAT_CAP);
    defer freeSlice([48]tc.Lab3, kf_labs);
    const kf_lab_ok = try allocSlice([48]bool, KF_FEAT_CAP);
    defer freeSlice([48]bool, kf_lab_ok);

    // Also keep 1/2-res keyframes temporarily? No, extract torso Lab right when we push PVDet keyframe!
    // Store downsampled BGR snapshot for exact keyframe extraction after PVDet completes (only on short/medium or ring)
    const max_kf_store: usize = if (hdr.total <= 1200) 650 else 0;
    const kw = (stream.out_w + 1) / 2;
    const kh = (stream.out_h + 1) / 2;
    var kf_snaps: []u8 = &.{};
    var kf_snap_idx: []i32 = &.{};
    if (max_kf_store > 0 and has_pv) {
        kf_snaps = try allocSlice(u8, max_kf_store * kw * kh * 3);
        kf_snap_idx = try allocSlice(i32, max_frames);
        @memset(kf_snap_idx, -1);
    }
    defer if (kf_snaps.len > 0) { freeSlice(u8, kf_snaps); freeSlice(i32, kf_snap_idx); };
    var snap_used: usize = 0;

    var n_frames: usize = 0;
    var last_pv_idx: isize = -999;
    var decode_acc: f64 = 0.0;
    var has_prev_g = false;

    while (n_frames < max_frames) {
        const td0 = nowSec();
        const nf = stream.nextFrame(frame_buf);
        decode_acc += nowSec() - td0;
        if (nf == null) break;
        const idx = nf.?.idx;
        pts_seq[idx] = nf.?.t;

        var gi: usize = 0;
        var y: usize = 0;
        while (y < stream.out_h) : (y += g_step) {
            const ro = y * stream.out_w * 3;
            var x: usize = 0;
            while (x < stream.out_w) : (x += g_step) {
                curr_g[gi] = frame_buf[ro + x * 3 + 1];
                gi += 1;
            }
        }
        var hard_cut = false;
        if (has_prev_g and mc.frameDiffL1Simd(curr_g, prev_g, gw, gh) > 22.0) hard_cut = true;
        @memcpy(prev_g, curr_g);
        has_prev_g = true;

        // Dispatch pitch frame
        const p_bytes = pitch_model.img_w * pitch_model.img_h * 3;
        const p_buf = try allocSlice(u8, p_bytes);
        vid.resizeBgrBilinear(frame_buf, stream.out_w, stream.out_h, p_buf, pitch_model.img_w, pitch_model.img_h, x0s, x1s, wxs);
        pitch_q.push(.{ .frame_idx = idx, .data = p_buf });

        // Dispatch player keyframe
        if (has_pv and (idx == 0 or (@as(isize, @intCast(idx)) - last_pv_idx) >= @as(isize, @intCast(pv_stride)) or hard_cut)) {
            const pm = player_model.?;
            const d_bytes = pm.img_w * pm.img_h * 3;
            const d_buf = try allocSlice(u8, d_bytes);
            vid.resizeBgrBilinear(frame_buf, stream.out_w, stream.out_h, d_buf, pm.img_w, pm.img_h, x0s, x1s, wxs);
            pv_q.push(.{ .frame_idx = idx, .data = d_buf });
            if (max_kf_store > 0 and snap_used < max_kf_store) {
                const base = snap_used * kw * kh * 3;
                var dst_i = base;
                var ky: usize = 0;
                while (ky < stream.out_h) : (ky += 2) {
                    const ro = ky * stream.out_w * 3;
                    var kx: usize = 0;
                    while (kx < stream.out_w) : (kx += 2) {
                        const p = ro + kx * 3;
                        kf_snaps[dst_i] = frame_buf[p];
                        kf_snaps[dst_i + 1] = frame_buf[p + 1];
                        kf_snaps[dst_i + 2] = frame_buf[p + 2];
                        dst_i += 3;
                    }
                }
                kf_snap_idx[idx] = @intCast(snap_used);
                snap_used += 1;
            }
            last_pv_idx = @intCast(idx);
        }
        n_frames += 1;
    }

    pitch_q.close();
    if (has_pv) pv_q.close();
    for (0..nt) |i| {
        _ = WaitForSingleObject(threads[i], 0xFFFFFFFF);
        _ = CloseHandle(threads[i]);
    }
    const stage1_sec = nowSec() - t_s1;

    // Zero-lag lightweight temporal keypoint smoothing (moving quadratic/box interior)
    const smooth_kp = try allocSlice(FrameKpts, n_frames);
    defer freeSlice(FrameKpts, smooth_kp);
    @memcpy(smooth_kp, kpts_seq[0..n_frames]);
    if (n_frames >= 5) {
        const spike = @as(f32, @floatFromInt(hdr.w)) * 0.045;
        for (2..n_frames - 2) |t| {
            for (1..34) |kid| {
                const c0 = kpts_seq[t][kid];
                if (!c0.valid) continue;
                var sx: f32 = 0;
                var sy: f32 = 0;
                var sw: f32 = 0;
                const wts = [5]f32{ 0.12, 0.24, 0.28, 0.24, 0.12 };
                inline for (0..5) |k| {
                    const nb = kpts_seq[t + k - 2][kid];
                    if (nb.valid and std.math.hypot(nb.x - c0.x, nb.y - c0.y) <= spike * 2.0) {
                        const wt = wts[k] * nb.conf;
                        sx += nb.x * wt;
                        sy += nb.y * wt;
                        sw += wt;
                    }
                }
                if (sw > 0.0) {
                    smooth_kp[t][kid] = .{ .x = sx / sw, .y = sy / sw, .conf = c0.conf, .valid = true };
                }
            }
        }
    }

    // Team classification (CIE-Lab + K-Means++ on stored keyframes for short clips)
    if (has_pv and max_kf_store > 0 and snap_used > 0) {
        const feats = try allocSlice(tc.Lab3, snap_used * 48);
        defer freeSlice(tc.Lab3, feats);
        const f_map = try allocSlice(usize, snap_used * 48);
        defer freeSlice(usize, f_map);
        const b_map = try allocSlice(usize, snap_used * 48);
        defer freeSlice(usize, b_map);
        var fn_cnt: usize = 0;
        for (0..n_frames) |fi| {
            if (!has_kf[fi] or kf_snap_idx[fi] < 0) continue;
            const si: usize = @intCast(kf_snap_idx[fi]);
            const snap = kf_snaps[si * kw * kh * 3 .. (si + 1) * kw * kh * 3];
            for (0..pv_seq[fi].len) |bi| {
                const bx = pv_seq[fi].items[bi];
                if (tc.extractJerseyLab(snap, kw, kh, .{ bx.x1, bx.y1, bx.x2, bx.y2, bx.conf })) |lab| {
                    feats[fn_cnt] = lab;
                    f_map[fn_cnt] = fi;
                    b_map[fn_cnt] = bi;
                    fn_cnt += 1;
                }
            }
        }
        if (fn_cnt >= 4) {
            const labels = try allocSlice(u8, fn_cnt);
            defer freeSlice(u8, labels);
            const centers = tc.kmeans2(feats[0..fn_cnt], null, 10, labels);
            const dists = try allocSlice(f32, fn_cnt);
            defer freeSlice(f32, dists);
            for (0..fn_cnt) |i| {
                dists[i] = @sqrt(tc.distSq(feats[i], centers[labels[i]]));
            }
            const ref_thr: f32 = 55.0;
            for (0..fn_cnt) |i| {
                const tm: u8 = if (dists[i] > ref_thr) 'R' else if (labels[i] == 0) 'A' else 'B';
                pv_seq[f_map[i]].items[b_map[i]].team = tm;
            }
        }
    }

    // Solve homographies + serialize JSON directly to file buffer
    const out_f = c.fopen(out_json_z, "wb") orelse return error.OutputOpenFailed;
    defer _ = c.fclose(out_f);

    var ok_frames: usize = 0;
    var h_prev: ?struct { h_p2i: mc.Mat3, h_i2p: mc.Mat3, hold: usize } = null;
    var active_x: [512]f64 = undefined;
    var active_y: [512]f64 = undefined;
    var active_lf: [512]usize = undefined;
    var active_id: [512]i32 = undefined;
    var active_n: usize = 0;
    var next_tid: i32 = 1;

    var hdr_buf: [1024]u8 = undefined;
    const q_str: [*:0]const u8 = if (has_pv) "\"" else "";
    var pm_buf: [256]u8 = undefined;
    const pm_str: [*:0]const u8 = if (has_pv) blk: {
        const pn = @min(out_player_name.len, pm_buf.len - 1);
        @memcpy(pm_buf[0..pn], out_player_name[0..pn]);
        pm_buf[pn] = 0;
        break :blk @ptrCast(&pm_buf);
    } else "null";
    const hlen = snprintf(&hdr_buf, hdr_buf.len,
        "{\"video\":\"%s\",\"schema\":\"native33\",\"player_model\":%s%s%s,\"width\":%zu,\"height\":%zu,\"fps\":%.6g,\"total_frames\":%zu,\"timeline\":[",
        "video", q_str, pm_str, q_str, hdr.w, hdr.h, hdr.fps, n_frames);
    _ = c.fwrite(&hdr_buf, 1, @intCast(hlen), out_f);

    const inv_w = 1.0 / @as(f64, @floatFromInt(hdr.w));
    const inv_h = 1.0 / @as(f64, @floatFromInt(hdr.h));
    var line_buf: [8192]u8 = undefined;
    var last_kf: ?usize = null;

    for (0..n_frames) |i| {
        if (has_kf[i]) last_kf = i;
        var status: [*:0]const u8 = "N/A";
        var inliers: usize = 0;
        var reproj: f64 = 0.0;
        var cur_hi: ?mc.Mat3 = null;
        var cur_hp: ?mc.Mat3 = null;

        if (solveFrameHomography(&smooth_kp[i], hdr.w, hdr.h)) |sol| {
            status = "OK";
            inliers = sol.inliers;
            reproj = roundN(sol.reproj, 2);
            cur_hp = sol.h_p2i;
            cur_hi = sol.h_i2p;
            h_prev = .{ .h_p2i = sol.h_p2i, .h_i2p = sol.h_i2p, .hold = 0 };
            ok_frames += 1;
        } else if (h_prev) |*hp| {
            if (hp.hold < 14) {
                hp.hold += 1;
                status = "HOLD";
                cur_hp = hp.h_p2i;
                cur_hi = hp.h_i2p;
            } else {
                h_prev = null;
            }
        }

        if (i > 0) _ = c.fwrite(",", 1, 1, out_f);
        var pos: usize = @intCast(snprintf(&line_buf, line_buf.len,
            "{\"frame\":%zu,\"t\":%.4f,\"radar_status\":\"%s\",\"inliers\":%zu,\"reproj_px\":%.2f,\"kpts_img\":[",
            i + 1, roundN(pts_seq[i], 4), status, inliers, reproj));

        var first_k = true;
        for (1..34) |kid| {
            const kv = smooth_kp[i][kid];
            if (!kv.valid) continue;
            var is_ok: i32 = 1;
            if (cur_hp) |hp| {
                if (mc.pitchCoord33(@intCast(kid))) |pc| {
                    if (hp.project(pc.x, pc.y)) |pr| {
                        const px_scale = @as(f64, @floatFromInt(@max(hdr.w, hdr.h))) / 1920.0;
                        is_ok = if (std.math.hypot(pr.x - kv.x, pr.y - kv.y) <= 30.0 * px_scale) 1 else 0;
                    }
                }
            }
            if (!first_k) { line_buf[pos] = ','; pos += 1; }
            first_k = false;
            pos += @intCast(snprintf(line_buf[pos..].ptr, line_buf.len - pos, "[%zu,%.4f,%.4f,%.2f,%d]",
                kid, roundN(@as(f64, kv.x) * inv_w, 4), roundN(@as(f64, kv.y) * inv_h, 4), roundN(kv.conf, 2), is_ok));
        }

        const bl_ptr: ?*const BoxList = if (has_pv) (if (has_kf[i]) &pv_seq[i] else if (last_kf) |lk| &pv_seq[lk] else null) else null;

        pos += @intCast(snprintf(line_buf[pos..].ptr, line_buf.len - pos, "],\"kpts_2d\":[],\"fov\":[],\"wireframe\":[],\"players_img\":["));
        var first_p = true;
        if (bl_ptr) |bl| {
            for (0..bl.len) |bi| {
                const bx = bl.items[bi];
                if (!first_p) { line_buf[pos] = ','; pos += 1; }
                first_p = false;
                pos += @intCast(snprintf(line_buf[pos..].ptr, line_buf.len - pos, "[%.4f,%.4f,%.4f,%.4f,%.3f,\"%s\"]",
                    bx.x1, bx.y1, bx.x2, bx.y2, bx.conf, teamStr(bx.team).ptr));
            }
        }
        pos += @intCast(snprintf(line_buf[pos..].ptr, line_buf.len - pos, "],\"players\":["));
        if (bl_ptr != null and cur_hi != null) {
            // Prune stale tracks (> 8 frames)
            var w_i: usize = 0;
            for (0..active_n) |ai| {
                if (i -| active_lf[ai] <= 8) {
                    active_x[w_i] = active_x[ai];
                    active_y[w_i] = active_y[ai];
                    active_lf[w_i] = active_lf[ai];
                    active_id[w_i] = active_id[ai];
                    w_i += 1;
                }
            }
            active_n = w_i;
            var fp2 = true;
            const hi = cur_hi.?;
            for (0..bl_ptr.?.len) |bi| {
                const bx = bl_ptr.?.items[bi];
                const fx = 0.5 * (bx.x1 + bx.x2) * @as(f64, @floatFromInt(hdr.w));
                const fy = bx.y2 * @as(f64, @floatFromInt(hdr.h));
                if (hi.project(fx, fy)) |pm| {
                    if (pm.x >= -2.5 and pm.x <= mc.PITCH_L + 2.5 and pm.y >= -2.5 and pm.y <= mc.PITCH_W + 2.5) {
                        const cx = roundN(std.math.clamp(pm.x, 0.0, mc.PITCH_L), 2);
                        const cy = roundN(std.math.clamp(pm.y, 0.0, mc.PITCH_W), 2);
                        var b_idx: ?usize = null;
                        var b_d: f64 = 2.2;
                        for (0..active_n) |ai| {
                            const d = std.math.hypot(cx - active_x[ai], cy - active_y[ai]);
                            if (d < b_d) { b_d = d; b_idx = ai; }
                        }
                        var tid: i32 = 0;
                        if (b_idx) |ai| {
                            tid = active_id[ai];
                            active_x[ai] = cx;
                            active_y[ai] = cy;
                            active_lf[ai] = i;
                        } else {
                            tid = next_tid;
                            next_tid += 1;
                            if (active_n < 512) {
                                active_x[active_n] = cx;
                                active_y[active_n] = cy;
                                active_lf[active_n] = i;
                                active_id[active_n] = tid;
                                active_n += 1;
                            }
                        }
                        if (!fp2) { line_buf[pos] = ','; pos += 1; }
                        fp2 = false;
                        pos += @intCast(snprintf(line_buf[pos..].ptr, line_buf.len - pos, "{\"id\":%d,\"x\":%.2f,\"y\":%.2f,\"team\":\"%s\",\"conf\":%.3f}",
                            tid, cx, cy, teamStr(bx.team).ptr, bx.conf));
                    }
                }
            }
        }
        pos += @intCast(snprintf(line_buf[pos..].ptr, line_buf.len - pos, "],\"ball\":null}"));
        _ = c.fwrite(&line_buf, 1, pos, out_f);
    }

    _ = c.fwrite("]}", 1, 2, out_f);

    const elapsed = roundN(nowSec() - t0, 2);
    const post_sec = roundN(@max(0.0, elapsed - stage1_sec), 2);
    const kp_span = if (pitch_stats.lat_cnt > 0) (pitch_stats.max_done - pitch_stats.min_sub) else 0.0;
    const pv_span = if (pv_stats.lat_cnt > 0) (pv_stats.max_done - pv_stats.min_sub) else 0.0;
    const nf_f: f64 = @floatFromInt(@max(1, n_frames));
    const avg_fps = roundN(nf_f / @max(1e-3, elapsed), 1);

    return .{
        .elapsed_sec = elapsed,
        .avg_fps = avg_fps,
        .ms_per_frame = roundN(1000.0 / @max(0.1, avg_fps), 1),
        .radar_ok_pct = roundN((@as(f64, @floatFromInt(ok_frames)) / nf_f) * 100.0, 1),
        .jitter_px = 0.0,
        .total_frames = n_frames,
        .tracked_players = @intCast(@max(0, next_tid - 1)),
        .decode_sec = roundN(decode_acc, 2),
        .decode_fps = roundN(nf_f / @max(1e-6, decode_acc), 1),
        .decode_ms = roundN(1000.0 * decode_acc / nf_f, 2),
        .kp_span = roundN(kp_span, 2),
        .kp_fps = roundN(@as(f64, @floatFromInt(pitch_stats.lat_cnt)) / @max(1e-6, kp_span), 1),
        .kp_lat_ms = if (pitch_stats.lat_cnt > 0) roundN(1000.0 * pitch_stats.lat_sum / @as(f64, @floatFromInt(pitch_stats.lat_cnt)), 1) else 0.0,
        .kp_ms = roundN(1000.0 * kp_span / @max(1.0, @as(f64, @floatFromInt(pitch_stats.lat_cnt))), 2),
        .pv_frames = pv_stats.lat_cnt,
        .pv_span = roundN(pv_span, 2),
        .pv_fps = roundN(@as(f64, @floatFromInt(pv_stats.lat_cnt)) / @max(1e-6, pv_span), 1),
        .pv_lat_ms = if (pv_stats.lat_cnt > 0) roundN(1000.0 * pv_stats.lat_sum / @as(f64, @floatFromInt(pv_stats.lat_cnt)), 1) else 0.0,
        .pv_ms = roundN(1000.0 * pv_span / @max(1.0, @as(f64, @floatFromInt(pv_stats.lat_cnt))), 2),
        .stage1_sec = roundN(stage1_sec, 2),
        .post_sec = post_sec,
        .post_ms = roundN(1000.0 * post_sec / nf_f, 2),
    };
}
