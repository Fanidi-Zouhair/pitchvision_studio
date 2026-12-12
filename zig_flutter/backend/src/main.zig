//! PitchVision Studio Zig Backend — WinSock2 HTTP/1.1 API server on 127.0.0.1:8000.
const std = @import("std");
const c = std.c;
extern "c" fn snprintf(buf: [*]u8, n: usize, fmt: [*:0]const u8, ...) c_int;
extern "c" fn fseek(stream: *c.FILE, offset: c_long, whence: c_int) c_int;
extern "c" fn ftell(stream: *c.FILE) c_long;
const ov = @import("ov_c_api.zig");
const pipe = @import("pipeline.zig");

const SOCKET = usize;
const INVALID_SOCKET: SOCKET = std.math.maxInt(usize);
const WSADATA = extern struct { data: [408]u8 = std.mem.zeroes([408]u8) };
const sockaddr_in = extern struct {
    sin_family: u16,
    sin_port: u16,
    sin_addr: u32,
    sin_zero: [8]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
};

extern "ws2_32" fn WSAStartup(wVersionRequired: u16, lpWSAData: *WSADATA) callconv(.winapi) i32;
extern "ws2_32" fn socket(af: i32, stype: i32, proto: i32) callconv(.winapi) SOCKET;
extern "ws2_32" fn setsockopt(s: SOCKET, level: i32, optname: i32, optval: *const anyopaque, optlen: i32) callconv(.winapi) i32;
extern "ws2_32" fn bind(s: SOCKET, addr: *const sockaddr_in, namelen: i32) callconv(.winapi) i32;
extern "ws2_32" fn listen(s: SOCKET, backlog: i32) callconv(.winapi) i32;
extern "ws2_32" fn accept(s: SOCKET, addr: ?*anyopaque, addrlen: ?*i32) callconv(.winapi) SOCKET;
extern "ws2_32" fn recv(s: SOCKET, buf: [*]u8, len: i32, flags: i32) callconv(.winapi) i32;
extern "ws2_32" fn send(s: SOCKET, buf: [*]const u8, len: i32, flags: i32) callconv(.winapi) i32;
extern "ws2_32" fn closesocket(s: SOCKET) callconv(.winapi) i32;
extern "ws2_32" fn htons(hostshort: u16) callconv(.winapi) u16;
extern "ws2_32" fn htonl(hostlong: u32) callconv(.winapi) u32;

const ROOT = "C:\\Users\\hp\\Documents\\pitchvision-studio";

var g_pitch_f1: ?pipe.PitchModel = null;
var g_pv_a1: ?pipe.PlayerModel = null;

fn sendAll(sock: SOCKET, data: []const u8) void {
    var off: usize = 0;
    while (off < data.len) {
        const chunk: i32 = @intCast(@min(data.len - off, 65536));
        const n = send(sock, data[off..].ptr, chunk, 0);
        if (n <= 0) break;
        off += @intCast(n);
    }
}

fn sendJson(sock: SOCKET, status: []const u8, body: []const u8) void {
    var hdr: [512]u8 = undefined;
    const hn = snprintf(&hdr, hdr.len,
        "HTTP/1.1 %.*s\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        @as(c_int, @intCast(status.len)), status.ptr, body.len);
    sendAll(sock, hdr[0..@intCast(hn)]);
    sendAll(sock, body);
}

fn urlDecode(src: []const u8, dst: []u8) []u8 {
    var i: usize = 0;
    var o: usize = 0;
    while (i < src.len and o < dst.len - 1) {
        if (src[i] == '%' and i + 2 < src.len) {
            const hi = std.fmt.charToDigit(src[i + 1], 16) catch { dst[o] = src[i]; o += 1; i += 1; continue; };
            const lo = std.fmt.charToDigit(src[i + 2], 16) catch { dst[o] = src[i]; o += 1; i += 1; continue; };
            dst[o] = (hi << 4) | lo;
            o += 1;
            i += 3;
        } else if (src[i] == '+') {
            dst[o] = ' ';
            o += 1;
            i += 1;
        } else {
            dst[o] = src[i];
            o += 1;
            i += 1;
        }
    }
    dst[o] = 0;
    return dst[0..o];
}

fn getQueryParam(query: []const u8, key: []const u8, out_buf: []u8) ?[]u8 {
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        if (std.mem.indexOfScalar(u8, pair, '=')) |eq| {
            if (std.mem.eql(u8, pair[0..eq], key)) {
                return urlDecode(pair[eq + 1 ..], out_buf);
            }
        }
    }
    return null;
}

fn ensureModels() !void {
    if (g_pitch_f1 != null and g_pv_a1 != null) return;
    const ctx = try ov.getSharedApiAndCore(ROOT ++ "\\backend\\models\\.ov_cache");
    if (g_pitch_f1 == null) {
        g_pitch_f1 = try pipe.PitchModel.load(ctx.api, ctx.core, ROOT ++ "\\backend\\models\\model_F1_fused_fp16.xml");
    }
    if (g_pv_a1 == null) {
        g_pv_a1 = try pipe.PlayerModel.load(ctx.api, ctx.core, ROOT ++ "\\backend\\models\\pvdet_A1_fused_fp16.xml", "pvdet_A1_fused_fp16.xml");
    }
}

fn serveStaticFile(sock: SOCKET, full_path_z: [*:0]const u8, ctype: [*:0]const u8) void {
    const f = c.fopen(full_path_z, "rb") orelse {
        sendJson(sock, "404 Not Found", "{\"detail\":\"Not found\"}");
        return;
    };
    defer _ = c.fclose(f);
    _ = fseek(f, 0, 2); // SEEK_END
    const sz: usize = @intCast(@max(0, ftell(f)));
    _ = fseek(f, 0, 0); // SEEK_SET
    var hdr: [512]u8 = undefined;
    const hn = snprintf(&hdr, hdr.len,
        "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        ctype, sz);
    sendAll(sock, hdr[0..@intCast(hn)]);
    var buf: [65536]u8 = undefined;
    while (true) {
        const n = c.fread(&buf, 1, buf.len, f);
        if (n == 0) break;
        sendAll(sock, buf[0..n]);
    }
}

fn handleClient(client: SOCKET) void {
    defer _ = closesocket(client);
    var req_buf: [16384]u8 = undefined;
    const rlen = recv(client, &req_buf, @intCast(req_buf.len - 1), 0);
    if (rlen <= 0) return;
    req_buf[@intCast(rlen)] = 0;
    const req = req_buf[0..@intCast(rlen)];

    const line_end = std.mem.indexOf(u8, req, "\r\n") orelse return;
    const req_line = req[0..line_end];
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return;
    const target = parts.next() orelse return;

    if (std.mem.eql(u8, method, "OPTIONS")) {
        const resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        sendAll(client, resp);
        return;
    }

    var path = target;
    var query: []const u8 = "";
    if (std.mem.indexOfScalar(u8, target, '?')) |qi| {
        path = target[0..qi];
        query = target[qi + 1 ..];
    }

    if (std.mem.eql(u8, path, "/api/health")) {
        const body = "{\"status\":\"ok\",\"backend\":\"zig-0.17-simd\",\"device\":\"GPU+NPU\",\"models\":[{\"id\":\"model_F1\",\"label\":\"Model F1 — RepViT-M0.9 + FPN + SafeGAU (5K • 512x288)\",\"file\":\"model_F1_fp16.xml\"}],\"player_models\":[{\"id\":\"pvdet_A1\",\"label\":\"PVDet-A1 (RepViT-M0.9 • 960x544)\",\"file\":\"pvdet_A1_fused_fp16.xml\"}]}";
        sendJson(client, "200 OK", body);
        return;
    }

    if (std.mem.eql(u8, path, "/api/models")) {
        const body = "{\"models\":[{\"id\":\"model_F1\",\"label\":\"Model F1 — RepViT-M0.9 + FPN + SafeGAU (5K • 512x288)\",\"file\":\"model_F1_fp16.xml\"}],\"player_models\":[{\"id\":\"pvdet_A1\",\"label\":\"PVDet-A1 (RepViT-M0.9 • 960x544)\",\"file\":\"pvdet_A1_fused_fp16.xml\"}],\"videos\":[{\"filename\":\"Video Project 2.mp4\",\"size_mb\":15.9,\"source\":\"uploads\"}],\"default_video\":{\"filename\":\"Video Project 2.mp4\",\"video_url\":\"http://127.0.0.1:8000/uploads/Video%20Project%202.mp4\"}}";
        sendJson(client, "200 OK", body);
        return;
    }

    if (std.mem.eql(u8, path, "/api/gt") and std.mem.eql(u8, method, "GET")) {
        var fn_buf: [512]u8 = undefined;
        const fname = getQueryParam(query, "filename", &fn_buf) orelse "Video Project 2.mp4";
        const stem = if (std.mem.lastIndexOfScalar(u8, fname, '.')) |di| fname[0..di] else fname;
        var gp: [768]u8 = undefined;
        _ = snprintf(&gp, gp.len, ROOT ++ "\\backend\\outputs\\%.*s_user_gt.json", @as(c_int, @intCast(stem.len)), stem.ptr);
        serveStaticFile(client, @ptrCast(&gp), "application/json");
        return;
    }

    if (std.mem.startsWith(u8, path, "/outputs/")) {
        var dec_buf: [1024]u8 = undefined;
        const rel = urlDecode(path["/outputs/".len..], &dec_buf);
        var fp: [1400]u8 = undefined;
        _ = snprintf(&fp, fp.len, ROOT ++ "\\backend\\outputs\\%.*s", @as(c_int, @intCast(rel.len)), rel.ptr);
        serveStaticFile(client, @ptrCast(&fp), "application/json");
        return;
    }

    if (std.mem.startsWith(u8, path, "/uploads/")) {
        var dec_buf: [1024]u8 = undefined;
        const rel = urlDecode(path["/uploads/".len..], &dec_buf);
        var fp: [1400]u8 = undefined;
        _ = snprintf(&fp, fp.len, ROOT ++ "\\backend\\uploads\\%.*s", @as(c_int, @intCast(rel.len)), rel.ptr);
        serveStaticFile(client, @ptrCast(&fp), "video/mp4");
        return;
    }

    if (std.mem.eql(u8, path, "/api/analyze-existing") and std.mem.eql(u8, method, "POST")) {
        var fn_buf: [1024]u8 = undefined;
        const fname = getQueryParam(query, "filename", &fn_buf) orelse {
            sendJson(client, "400 Bad Request", "{\"detail\":\"Missing filename\"}");
            return;
        };
        var vp_buf: [1400]u8 = undefined;
        const vn = snprintf(&vp_buf, vp_buf.len, ROOT ++ "\\backend\\uploads\\%.*s", @as(c_int, @intCast(fname.len)), fname.ptr);
        const vp = vp_buf[0..@intCast(vn)];

        const stem = if (std.mem.lastIndexOfScalar(u8, fname, '.')) |di| fname[0..di] else fname;
        var out_json_z: [1400]u8 = undefined;
        _ = snprintf(&out_json_z, out_json_z.len, ROOT ++ "\\backend\\outputs\\%.*s_model_F1_analysis.json", @as(c_int, @intCast(stem.len)), stem.ptr);

        ensureModels() catch |err| {
            var eb: [256]u8 = undefined;
            const en = snprintf(&eb, eb.len, "{\"detail\":\"Model load error: %s\"}", @errorName(err).ptr);
            sendJson(client, "500 Internal Server Error", eb[0..@intCast(en)]);
            return;
        };

        const sum = pipe.runPipeline(&g_pitch_f1.?, &g_pv_a1.?, vp, @ptrCast(&out_json_z), "pvdet_A1_fused_fp16.xml") catch |err| {
            var eb: [256]u8 = undefined;
            const en = snprintf(&eb, eb.len, "{\"detail\":\"Pipeline error: %s\"}", @errorName(err).ptr);
            sendJson(client, "500 Internal Server Error", eb[0..@intCast(en)]);
            return;
        };

        var resp: [2048]u8 = undefined;
        const rn = snprintf(&resp, resp.len,
            "{\"model_id\":\"model_F1\",\"model_label\":\"Model F1 — RepViT-M0.9 + FPN + SafeGAU (5K • 512x288)\",\"player_model\":\"pvdet_A1_fused_fp16.xml\",\"schema\":\"native33\",\"elapsed_sec\":%.2f,\"avg_fps\":%.1f,\"ms_per_frame\":%.1f,\"jitter_px\":%.2f,\"summary\":{\"total_frames\":%zu,\"radar_ok_pct\":%.1f,\"tracked_players\":%zu},\"timings\":{\"stage1_sec\":%.2f,\"decode\":{\"total_sec\":%.2f,\"ms_per_frame\":%.2f,\"fps\":%.1f},\"keypoints\":{\"frames\":%zu,\"latency_ms\":%.1f,\"ms_per_frame\":%.2f,\"fps\":%.1f,\"span_sec\":%.2f},\"players\":{\"frames\":%zu,\"latency_ms\":%.1f,\"ms_per_frame\":%.2f,\"fps\":%.1f,\"span_sec\":%.2f},\"post_sec\":%.2f,\"post_ms_per_frame\":%.2f,\"total_sec\":%.2f,\"total_ms_per_frame\":%.2f}}",
            sum.elapsed_sec, sum.avg_fps, sum.ms_per_frame, sum.jitter_px,
            sum.total_frames, sum.radar_ok_pct, sum.tracked_players,
            sum.stage1_sec, sum.decode_sec, sum.decode_ms, sum.decode_fps,
            sum.total_frames, sum.kp_lat_ms, sum.kp_ms, sum.kp_fps, sum.kp_span,
            sum.pv_frames, sum.pv_lat_ms, sum.pv_ms, sum.pv_fps, sum.pv_span,
            sum.post_sec, sum.post_ms, sum.elapsed_sec, sum.ms_per_frame);
        sendJson(client, "200 OK", resp[0..@intCast(rn)]);
        return;
    }

    sendJson(client, "404 Not Found", "{\"detail\":\"Route not found\"}");
}

pub fn main() void {
    var wsa = WSADATA{};
    _ = WSAStartup(0x0202, &wsa);

    const srv = socket(2, 1, 6); // AF_INET, SOCK_STREAM, IPPROTO_TCP
    if (srv == INVALID_SOCKET) {
        _ = c.printf("socket() failed\n");
        return;
    }
    var yes: i32 = 1;
    _ = setsockopt(srv, 0xFFFF, 0x0004, &yes, @sizeOf(i32)); // SOL_SOCKET, SO_REUSEADDR

    const addr = sockaddr_in{
        .sin_family = 2,
        .sin_port = htons(8000),
        .sin_addr = htonl(0x7F000001), // 127.0.0.1
    };
    if (bind(srv, &addr, @sizeOf(sockaddr_in)) != 0) {
        _ = c.printf("bind() failed on 127.0.0.1:8000\n");
        return;
    }
    if (listen(srv, 16) != 0) {
        _ = c.printf("listen() failed\n");
        return;
    }
    _ = c.printf("PitchVision Studio Zig 0.17.1 backend listening on http://127.0.0.1:8000\n");

    while (true) {
        const client = accept(srv, null, null);
        if (client == INVALID_SOCKET) continue;
        handleClient(client);
    }
}
