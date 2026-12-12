//! CIE-Lab (sRGB LUT) + HSV pitch-green masking + K-Means++ ('A' / 'B' / 'REF') team classifier.
const std = @import("std");

var g_lut_ready: bool = false;
var g_srgb_lin: [256]f32 = undefined;

fn ensureLut() void {
    if (g_lut_ready) return;
    for (0..256) |i| {
        const v: f32 = @as(f32, @floatFromInt(i)) / 255.0;
        g_srgb_lin[i] = if (v > 0.04045) std.math.pow(f32, (v + 0.055) / 1.055, 2.4) else v / 12.92;
    }
    g_lut_ready = true;
}

pub const Lab3 = struct { l: f32, a: f32, b: f32 };

fn bgrToHsvCv(b: u8, g: u8, r: u8) struct { h: f32, s: f32, v: f32 } {
    const bf: f32 = @floatFromInt(b);
    const gf: f32 = @floatFromInt(g);
    const rf: f32 = @floatFromInt(r);
    const mx = @max(rf, @max(gf, bf));
    const mn = @min(rf, @min(gf, bf));
    const d = mx - mn;
    const s: f32 = if (mx > 1e-6) 255.0 * d / mx else 0.0;
    var h: f32 = 0.0;
    if (d > 1e-6) {
        if (@abs(mx - rf) < 1e-6) {
            var t = @mod((gf - bf) / d, 6.0);
            if (t < 0.0) t += 6.0;
            h = 30.0 * t;
        } else if (@abs(mx - gf) < 1e-6) {
            h = 30.0 * ((bf - rf) / d + 2.0);
        } else {
            h = 30.0 * ((rf - gf) / d + 4.0);
        }
    }
    return .{ .h = h, .s = s, .v = mx };
}

fn cbrtApprox(x: f32) f32 {
    return std.math.pow(f32, @max(x, 0.0), 1.0 / 3.0);
}

fn bgrToLabCv(b: u8, g: u8, r: u8) Lab3 {
    ensureLut();
    const rl = g_srgb_lin[r];
    const gl = g_srgb_lin[g];
    const bl = g_srgb_lin[b];
    const x = (0.412453 * rl + 0.357580 * gl + 0.180423 * bl) / 0.950456;
    const y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
    const z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;
    const fx = if (x > 0.008856) cbrtApprox(x) else 7.787 * x + 16.0 / 116.0;
    const fy = if (y > 0.008856) cbrtApprox(y) else 7.787 * y + 16.0 / 116.0;
    const fz = if (z > 0.008856) cbrtApprox(z) else 7.787 * z + 16.0 / 116.0;
    const ls = if (y > 0.008856) 116.0 * fy - 16.0 else 903.3 * y;
    return .{ .l = ls * 2.55, .a = 500.0 * (fx - fy) + 128.0, .b = 200.0 * (fy - fz) + 128.0 };
}

fn lessF32(_: void, a: f32, b: f32) bool {
    return a < b;
}

fn medianBuf(vals: []f32) f32 {
    if (vals.len == 0) return 0.0;
    std.mem.sort(f32, vals, {}, lessF32);
    const mid = vals.len / 2;
    return if (vals.len % 2 == 1) vals[mid] else 0.5 * (vals[mid - 1] + vals[mid]);
}

pub fn extractJerseyLab(bgr: []const u8, fw: usize, fh: usize, box: [5]f64) ?Lab3 {
    const bw = box[2] - box[0];
    const bh = box[3] - box[1];
    if (bw <= 0.0 or bh <= 0.0) return null;
    const x1: usize = @intFromFloat(@max(0.0, (box[0] + 0.22 * bw) * @as(f64, @floatFromInt(fw))));
    const x2: usize = @intFromFloat(@min(@as(f64, @floatFromInt(fw)), (box[2] - 0.22 * bw) * @as(f64, @floatFromInt(fw))));
    const y1: usize = @intFromFloat(@max(0.0, (box[1] + 0.18 * bh) * @as(f64, @floatFromInt(fh))));
    const y2: usize = @intFromFloat(@min(@as(f64, @floatFromInt(fh)), (box[1] + 0.52 * bh) * @as(f64, @floatFromInt(fh))));
    if (x2 <= x1 + 1 or y2 <= y1 + 1) return null;

    var ngl: [1024]f32 = undefined;
    var nga: [1024]f32 = undefined;
    var ngb: [1024]f32 = undefined;
    var al: [1024]f32 = undefined;
    var aa: [1024]f32 = undefined;
    var ab: [1024]f32 = undefined;
    var ng_n: usize = 0;
    var a_n: usize = 0;

    const tot = (x2 - x1) * (y2 - y1);
    var y = y1;
    while (y < y2 and a_n < 1024) : (y += 1) {
        const ro = y * fw * 3;
        var x = x1;
        while (x < x2 and a_n < 1024) : (x += 1) {
            const p = ro + x * 3;
            const b = bgr[p];
            const g = bgr[p + 1];
            const r = bgr[p + 2];
            const hsv = bgrToHsvCv(b, g, r);
            const lab = bgrToLabCv(b, g, r);
            al[a_n] = lab.l;
            aa[a_n] = lab.a;
            ab[a_n] = lab.b;
            a_n += 1;
            if (!(hsv.h >= 32.0 and hsv.h <= 92.0 and hsv.s >= 42.0 and hsv.v >= 35.0)) {
                ngl[ng_n] = lab.l;
                nga[ng_n] = lab.a;
                ngb[ng_n] = lab.b;
                ng_n += 1;
            }
        }
    }
    if (a_n == 0) return null;
    const min_ng = @max(4, @as(usize, @intFromFloat(0.20 * @as(f64, @floatFromInt(tot)))));
    if (ng_n >= min_ng) {
        return .{
            .l = medianBuf(ngl[0..ng_n]) * 0.65,
            .a = (medianBuf(nga[0..ng_n]) - 128.0) * 1.15,
            .b = (medianBuf(ngb[0..ng_n]) - 128.0) * 1.15,
        };
    }
    return .{
        .l = medianBuf(al[0..a_n]) * 0.65,
        .a = (medianBuf(aa[0..a_n]) - 128.0) * 1.15,
        .b = (medianBuf(ab[0..a_n]) - 128.0) * 1.15,
    };
}

pub fn distSq(a: Lab3, b: Lab3) f32 {
    const dl = a.l - b.l;
    const da = a.a - b.a;
    const db = a.b - b.b;
    return dl * dl + da * da + db * db;
}

pub fn kmeans2(feats: []const Lab3, init: ?[2]Lab3, iters: usize, labels: []u8) [2]Lab3 {
    const n = feats.len;
    var c0: Lab3 = undefined;
    var c1: Lab3 = undefined;
    if (init) |ic| {
        c0 = ic[0];
        c1 = ic[1];
    } else {
        var ml: f32 = 0;
        var ma: f32 = 0;
        var mb: f32 = 0;
        for (feats) |f| {
            ml += f.l;
            ma += f.a;
            mb += f.b;
        }
        const mean = Lab3{ .l = ml / @as(f32, @floatFromInt(n)), .a = ma / @as(f32, @floatFromInt(n)), .b = mb / @as(f32, @floatFromInt(n)) };
        var idx0: usize = 0;
        var bd: f32 = -1.0;
        for (feats, 0..) |f, i| {
            const d = distSq(f, mean);
            if (d > bd) {
                bd = d;
                idx0 = i;
            }
        }
        c0 = feats[idx0];
        var idx1: usize = 0;
        bd = -1.0;
        for (feats, 0..) |f, i| {
            const d = distSq(f, c0);
            if (d > bd) {
                bd = d;
                idx1 = i;
            }
        }
        c1 = feats[idx1];
    }

    @memset(labels, 0);
    for (0..iters) |it| {
        var changed = false;
        var s0 = Lab3{ .l = 0, .a = 0, .b = 0 };
        var s1 = Lab3{ .l = 0, .a = 0, .b = 0 };
        var n0: usize = 0;
        var n1: usize = 0;
        for (feats, 0..) |f, i| {
            const l: u8 = if (distSq(f, c1) < distSq(f, c0)) 1 else 0;
            if (l != labels[i]) {
                changed = true;
                labels[i] = l;
            }
            if (l == 0) {
                s0.l += f.l;
                s0.a += f.a;
                s0.b += f.b;
                n0 += 1;
            } else {
                s1.l += f.l;
                s1.a += f.a;
                s1.b += f.b;
                n1 += 1;
            }
        }
        if (n0 > 0) c0 = .{ .l = s0.l / @as(f32, @floatFromInt(n0)), .a = s0.a / @as(f32, @floatFromInt(n0)), .b = s0.b / @as(f32, @floatFromInt(n0)) };
        if (n1 > 0) c1 = .{ .l = s1.l / @as(f32, @floatFromInt(n1)), .a = s1.a / @as(f32, @floatFromInt(n1)), .b = s1.b / @as(f32, @floatFromInt(n1)) };
        if (!changed and it > 0) break;
    }
    return .{ c0, c1 };
}
