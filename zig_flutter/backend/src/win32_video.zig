//! Win32 Unicode-safe FFmpeg/FFprobe pipe + fast fixed-point bilinear resize.
const std = @import("std");
const c = std.c;
extern "c" fn snprintf(buf: [*]u8, n: usize, fmt: [*:0]const u8, ...) c_int;
const ov = @import("ov_c_api.zig");

const HANDLE = ?*anyopaque;
const INVALID_HANDLE_VALUE: HANDLE = @ptrFromInt(std.math.maxInt(usize));

const SECURITY_ATTRIBUTES = extern struct {
    nLength: u32,
    lpSecurityDescriptor: ?*anyopaque,
    bInheritHandle: i32,
};

const STARTUPINFOW = extern struct {
    cb: u32,
    lpReserved: ?[*:0]u16 = null,
    lpDesktop: ?[*:0]u16 = null,
    lpTitle: ?[*:0]u16 = null,
    dwX: u32 = 0,
    dwY: u32 = 0,
    dwXSize: u32 = 0,
    dwYSize: u32 = 0,
    dwXCountChars: u32 = 0,
    dwYCountChars: u32 = 0,
    dwFillAttribute: u32 = 0,
    dwFlags: u32 = 0,
    wShowWindow: u16 = 0,
    cbReserved2: u16 = 0,
    lpReserved2: ?*u8 = null,
    hStdInput: HANDLE = null,
    hStdOutput: HANDLE = null,
    hStdError: HANDLE = null,
};

const PROCESS_INFORMATION = extern struct {
    hProcess: HANDLE = null,
    hThread: HANDLE = null,
    dwProcessId: u32 = 0,
    dwThreadId: u32 = 0,
};

extern "kernel32" fn CreatePipe(hReadPipe: *HANDLE, hWritePipe: *HANDLE, lpPipeAttributes: *SECURITY_ATTRIBUTES, nSize: u32) callconv(.winapi) i32;
extern "kernel32" fn SetHandleInformation(hObject: HANDLE, dwMask: u32, dwFlags: u32) callconv(.winapi) i32;
extern "kernel32" fn CreateProcessW(lpApplicationName: ?[*:0]const u16, lpCommandLine: [*:0]u16, lpProcessAttributes: ?*anyopaque, lpThreadAttributes: ?*anyopaque, bInheritHandles: i32, dwCreationFlags: u32, lpEnvironment: ?*anyopaque, lpCurrentDirectory: ?[*:0]const u16, lpStartupInfo: *STARTUPINFOW, lpProcessInformation: *PROCESS_INFORMATION) callconv(.winapi) i32;
extern "kernel32" fn ReadFile(hFile: HANDLE, lpBuffer: [*]u8, nNumberOfBytesToRead: u32, lpNumberOfBytesRead: *u32, lpOverlapped: ?*anyopaque) callconv(.winapi) i32;
extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) i32;
extern "kernel32" fn WaitForSingleObject(hHandle: HANDLE, dwMilliseconds: u32) callconv(.winapi) u32;
extern "kernel32" fn TerminateProcess(hProcess: HANDLE, uExitCode: u32) callconv(.winapi) i32;

pub const VideoHeader = struct {
    fps: f64,
    total: usize,
    w: usize,
    h: usize,
};

fn parseFps(s: []const u8) f64 {
    if (std.mem.indexOfScalar(u8, s, '/')) |idx| {
        const num = std.fmt.parseFloat(f64, s[0..idx]) catch return 30.0;
        const den = std.fmt.parseFloat(f64, s[idx + 1 ..]) catch return 30.0;
        if (den > 0.0) {
            const v = num / den;
            if (v >= 1.0 and v <= 240.0) return v;
        }
        return 30.0;
    }
    const v = std.fmt.parseFloat(f64, s) catch return 30.0;
    return if (v >= 1.0 and v <= 240.0) v else 30.0;
}

pub fn probeHeader(video_path_u8: []const u8) !VideoHeader {
    var sa = SECURITY_ATTRIBUTES{ .nLength = @sizeOf(SECURITY_ATTRIBUTES), .lpSecurityDescriptor = null, .bInheritHandle = 1 };
    var rd: HANDLE = null;
    var wr: HANDLE = null;
    if (CreatePipe(&rd, &wr, &sa, 0) == 0) return error.PipeFailed;
    _ = SetHandleInformation(rd, 1, 0);

    var cmd_u8: [1200]u8 = undefined;
    var path_z: [1024]u8 = undefined;
    @memcpy(path_z[0..video_path_u8.len], video_path_u8);
    path_z[video_path_u8.len] = 0;
    const cn = snprintf(&cmd_u8, cmd_u8.len, "ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 \"%s\"", &path_z);
    var cmd_w: [1200]u16 = undefined;
    _ = ov.utf8ToWideBuf(cmd_u8[0..@intCast(cn)], &cmd_w);

    var si = STARTUPINFOW{
        .cb = @sizeOf(STARTUPINFOW),
        .dwFlags = 0x100, // STARTF_USESTDHANDLES
        .hStdInput = INVALID_HANDLE_VALUE,
        .hStdOutput = wr,
        .hStdError = null,
    };
    var pi = PROCESS_INFORMATION{};
    const ok = CreateProcessW(null, @ptrCast(&cmd_w), null, null, 1, 0x08000000, null, null, &si, &pi);
    _ = CloseHandle(wr);
    if (ok == 0) {
        _ = CloseHandle(rd);
        return error.FfprobeFailed;
    }

    var buf: [512]u8 = undefined;
    var total_got: usize = 0;
    while (total_got < buf.len - 1) {
        var got: u32 = 0;
        if (ReadFile(rd, buf[total_got..].ptr, @intCast(buf.len - 1 - total_got), &got, null) == 0 or got == 0) break;
        total_got += got;
    }
    _ = CloseHandle(rd);
    _ = WaitForSingleObject(pi.hProcess, 10000);
    _ = CloseHandle(pi.hThread);
    _ = CloseHandle(pi.hProcess);

    const out = buf[0..total_got];
    var line = out;
    if (std.mem.indexOfAny(u8, out, "\r\n")) |nl| line = out[0..nl];

    var it = std.mem.splitScalar(u8, line, ',');
    const ws = it.next() orelse return error.BadProbe;
    const hs = it.next() orelse return error.BadProbe;
    const fs = it.next() orelse return error.BadProbe;
    const ts = it.next();

    const w = std.fmt.parseInt(usize, std.mem.trim(u8, ws, " \r\n"), 10) catch return error.BadProbe;
    const h = std.fmt.parseInt(usize, std.mem.trim(u8, hs, " \r\n"), 10) catch return error.BadProbe;
    const fps = parseFps(std.mem.trim(u8, fs, " \r\n"));
    const tot = if (ts) |s| (std.fmt.parseInt(usize, std.mem.trim(u8, s, " \r\n"), 10) catch 0) else 0;
    return .{ .fps = fps, .total = tot, .w = w, .h = h };
}

pub const FfmpegStream = struct {
    rd: HANDLE,
    pi: PROCESS_INFORMATION,
    out_w: usize,
    out_h: usize,
    frame_bytes: usize,
    inv_fps: f64,
    idx: usize,

    pub fn open(video_path_u8: []const u8, hdr: VideoHeader, max_w: usize, max_h: usize) !FfmpegStream {
        const use_scale = (hdr.w > max_w or hdr.h > max_h);
        const out_w = if (use_scale) max_w else hdr.w;
        const out_h = if (use_scale) max_h else hdr.h;
        const fb = out_w * out_h * 3;

        var sa = SECURITY_ATTRIBUTES{ .nLength = @sizeOf(SECURITY_ATTRIBUTES), .lpSecurityDescriptor = null, .bInheritHandle = 1 };
        var rd: HANDLE = null;
        var wr: HANDLE = null;
        const pipe_sz: u32 = @intCast(@min(fb * 4, 8 * 1024 * 1024));
        if (CreatePipe(&rd, &wr, &sa, pipe_sz) == 0) return error.PipeFailed;
        _ = SetHandleInformation(rd, 1, 0);

        var path_z: [1024]u8 = undefined;
        @memcpy(path_z[0..video_path_u8.len], video_path_u8);
        path_z[video_path_u8.len] = 0;

        var cmd_u8: [1400]u8 = undefined;
        const cn = if (use_scale)
            snprintf(&cmd_u8, cmd_u8.len, "ffmpeg -hide_banner -loglevel error -threads 4 -i \"%s\" -fps_mode passthrough -vf scale=%zu:%zu:flags=fast_bilinear -pix_fmt bgr24 -f rawvideo pipe:1", &path_z, out_w, out_h)
        else
            snprintf(&cmd_u8, cmd_u8.len, "ffmpeg -hide_banner -loglevel error -threads 4 -i \"%s\" -fps_mode passthrough -pix_fmt bgr24 -f rawvideo pipe:1", &path_z);

        var cmd_w: [1400]u16 = undefined;
        _ = ov.utf8ToWideBuf(cmd_u8[0..@intCast(cn)], &cmd_w);

        var si = STARTUPINFOW{
            .cb = @sizeOf(STARTUPINFOW),
            .dwFlags = 0x100,
            .hStdInput = INVALID_HANDLE_VALUE,
            .hStdOutput = wr,
            .hStdError = null,
        };
        var pi = PROCESS_INFORMATION{};
        const ok = CreateProcessW(null, @ptrCast(&cmd_w), null, null, 1, 0x08000000, null, null, &si, &pi);
        _ = CloseHandle(wr);
        if (ok == 0) {
            _ = CloseHandle(rd);
            return error.FfmpegFailed;
        }
        return .{
            .rd = rd,
            .pi = pi,
            .out_w = out_w,
            .out_h = out_h,
            .frame_bytes = fb,
            .inv_fps = 1.0 / hdr.fps,
            .idx = 0,
        };
    }

    pub fn nextFrame(self: *FfmpegStream, dst: []u8) ?struct { idx: usize, t: f64 } {
        var got_total: usize = 0;
        while (got_total < self.frame_bytes) {
            const rem = self.frame_bytes - got_total;
            const chunk: u32 = @intCast(@min(rem, 1 << 20));
            var got: u32 = 0;
            if (ReadFile(self.rd, dst[got_total..].ptr, chunk, &got, null) == 0 or got == 0) break;
            got_total += got;
        }
        if (got_total < self.frame_bytes) return null;
        const i = self.idx;
        self.idx += 1;
        return .{ .idx = i, .t = @as(f64, @floatFromInt(i)) * self.inv_fps };
    }

    pub fn close(self: *FfmpegStream) void {
        _ = CloseHandle(self.rd);
        _ = TerminateProcess(self.pi.hProcess, 0);
        _ = WaitForSingleObject(self.pi.hProcess, 2000);
        _ = CloseHandle(self.pi.hThread);
        _ = CloseHandle(self.pi.hProcess);
    }
};

/// Fast fixed-point BGR24 bilinear resize.
pub fn resizeBgrBilinear(src: []const u8, sw: usize, sh: usize, dst: []u8, dw: usize, dh: usize, x0s: []usize, x1s: []usize, wxs: []u32) void {
    if (sw == dw and sh == dh) {
        @memcpy(dst[0 .. sw * sh * 3], src[0 .. sw * sh * 3]);
        return;
    }
    const scale_x: f32 = @as(f32, @floatFromInt(sw)) / @as(f32, @floatFromInt(dw));
    const scale_y: f32 = @as(f32, @floatFromInt(sh)) / @as(f32, @floatFromInt(dh));
    const max_sx = sw - 1;
    const max_sy = sh - 1;
    for (0..dw) |dx| {
        const gx = @max(0.0, (@as(f32, @floatFromInt(dx)) + 0.5) * scale_x - 0.5);
        const x0 = @min(@as(usize, @intFromFloat(gx)), max_sx);
        const x1 = @min(x0 + 1, max_sx);
        const fx = std.math.clamp(gx - @as(f32, @floatFromInt(x0)), 0.0, 1.0);
        x0s[dx] = x0 * 3;
        x1s[dx] = x1 * 3;
        wxs[dx] = @intFromFloat(fx * 256.0 + 0.5);
    }
    const ss = sw * 3;
    const ds = dw * 3;
    for (0..dh) |dy| {
        const gy = @max(0.0, (@as(f32, @floatFromInt(dy)) + 0.5) * scale_y - 0.5);
        const y0 = @min(@as(usize, @intFromFloat(gy)), max_sy);
        const y1 = @min(y0 + 1, max_sy);
        const fy = std.math.clamp(gy - @as(f32, @floatFromInt(y0)), 0.0, 1.0);
        const wy: u32 = @intFromFloat(fy * 256.0 + 0.5);
        const iwy: u32 = 256 - wy;
        const r0 = src[y0 * ss ..];
        const r1 = src[y1 * ss ..];
        const out_r = dst[dy * ds ..];
        for (0..dw) |dx| {
            const idx0 = x0s[dx];
            const idx1 = x1s[dx];
            const wx = wxs[dx];
            const iwx = 256 - wx;
            const o = dx * 3;
            const t0 = @as(u32, r0[idx0]) * iwx + @as(u32, r0[idx1]) * wx;
            const b0 = @as(u32, r1[idx0]) * iwx + @as(u32, r1[idx1]) * wx;
            out_r[o] = @intCast((t0 * iwy + b0 * wy + 32768) >> 16);

            const t1 = @as(u32, r0[idx0 + 1]) * iwx + @as(u32, r0[idx1 + 1]) * wx;
            const b1 = @as(u32, r1[idx0 + 1]) * iwx + @as(u32, r1[idx1 + 1]) * wx;
            out_r[o + 1] = @intCast((t1 * iwy + b1 * wy + 32768) >> 16);

            const t2 = @as(u32, r0[idx0 + 2]) * iwx + @as(u32, r0[idx1 + 2]) * wx;
            const b2 = @as(u32, r1[idx0 + 2]) * iwx + @as(u32, r1[idx1 + 2]) * wx;
            out_r[o + 2] = @intCast((t2 * iwy + b2 * wy + 32768) >> 16);
        }
    }
}
