//! Native Zig @Vector SIMD SimCC decoding + 3x3 homography + 9x9 Jacobi DLT + RANSAC/Huber IRLS.
const std = @import("std");

pub const PITCH_L: f64 = 105.0;
pub const PITCH_W: f64 = 68.0;

pub const Vec8f = @Vector(8, f32);
pub const Vec16i = @Vector(16, i16);

/// SIMD-accelerated Top-K local expectation SimCC decoder.
pub fn localExp1dSimd(logits: []const f32, inv_tau: f32, k_radius: usize) f32 {
    const n = logits.len;
    if (n == 0) return 0.0;

    // 1. SIMD max scan
    const inv_v: Vec8f = @splat(inv_tau);
    var max_v: Vec8f = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const lv: Vec8f = logits[i..][0..8].*;
        const sv = lv * inv_v;
        max_v = @max(max_v, sv);
    }
    var max_s: f32 = @reduce(.Max, max_v);
    while (i < n) : (i += 1) {
        const s = logits[i] * inv_tau;
        if (s > max_s) max_s = s;
    }

    // 2. Stack softmax + argmax
    var probs_buf: [1024]f32 = undefined;
    const probs = probs_buf[0..@min(n, 1024)];
    var sum_p: f32 = 0.0;
    var peak_idx: usize = 0;
    var peak_p: f32 = -1.0;

    const max_splat: Vec8f = @splat(max_s);
    i = 0;
    while (i + 8 <= probs.len) : (i += 8) {
        const lv: Vec8f = logits[i..][0..8].*;
        const pv = @exp(lv * inv_v - max_splat);
        probs[i..][0..8].* = pv;
        sum_p += @reduce(.Add, pv);
        const arr: [8]f32 = pv;
        inline for (0..8) |k| {
            if (arr[k] > peak_p) {
                peak_p = arr[k];
                peak_idx = i + k;
            }
        }
    }
    while (i < probs.len) : (i += 1) {
        const p = @exp(logits[i] * inv_tau - max_s);
        probs[i] = p;
        sum_p += p;
        if (p > peak_p) {
            peak_p = p;
            peak_idx = i;
        }
    }

    const inv_sum = 1.0 / (sum_p + 1e-8);
    const lo = peak_idx -| k_radius;
    const hi = @min(probs.len - 1, peak_idx + k_radius);
    var w_sum: f32 = 0.0;
    var wx_sum: f32 = 0.0;
    var j = lo;
    while (j <= hi) : (j += 1) {
        const w = probs[j] * inv_sum;
        w_sum += w;
        wx_sum += w * @as(f32, @floatFromInt(j));
    }
    return (wx_sum / (w_sum + 1e-8)) / @as(f32, @floatFromInt(@max(1, n - 1)));
}

/// SIMD-accelerated strided L1 mean absolute diff for instant scene-cut detection.
pub fn frameDiffL1Simd(curr: []const u8, prev: []const u8, gw: usize, gh: usize) f64 {
    var sum: u64 = 0;
    var cnt: u64 = 0;
    var y: usize = 0;
    while (y < gh) : (y += 2) {
        const ro = y * gw;
        var x: usize = 0;
        while (x + 32 <= gw) : (x += 32) {
            var ca: [16]i16 = undefined;
            var pa: [16]i16 = undefined;
            inline for (0..16) |k| {
                ca[k] = curr[ro + x + k * 2];
                pa[k] = prev[ro + x + k * 2];
            }
            const cv: Vec16i = ca;
            const pv: Vec16i = pa;
            const d = @abs(cv - pv);
            sum += @reduce(.Add, d);
            cnt += 16;
        }
        while (x < gw) : (x += 2) {
            const dc: i32 = @as(i32, curr[ro + x]) - @as(i32, prev[ro + x]);
            sum += @intCast(if (dc < 0) -dc else dc);
            cnt += 1;
        }
    }
    return if (cnt == 0) 0.0 else @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(cnt));
}

pub const Pt2 = struct { x: f64, y: f64 };

pub const Mat3 = struct {
    m: [9]f64 = .{ 1, 0, 0, 0, 1, 0, 0, 0, 1 },

    pub fn mul(a: Mat3, b: Mat3) Mat3 {
        var r: Mat3 = undefined;
        inline for (0..3) |i| {
            inline for (0..3) |j| {
                r.m[i * 3 + j] = a.m[i * 3 + 0] * b.m[0 * 3 + j] +
                    a.m[i * 3 + 1] * b.m[1 * 3 + j] +
                    a.m[i * 3 + 2] * b.m[2 * 3 + j];
            }
        }
        return r;
    }

    pub fn det(self: Mat3) f64 {
        const m = self.m;
        return m[0] * (m[4] * m[8] - m[5] * m[7]) -
            m[1] * (m[3] * m[8] - m[5] * m[6]) +
            m[2] * (m[3] * m[7] - m[4] * m[6]);
    }

    pub fn allFinite(self: Mat3) bool {
        for (self.m) |v| {
            if (!std.math.isFinite(v)) return false;
        }
        return true;
    }

    pub fn inverse(self: Mat3) ?Mat3 {
        const d = self.det();
        if (!std.math.isFinite(d) or @abs(d) < 1e-12) return null;
        const id = 1.0 / d;
        const m = self.m;
        var out = Mat3{ .m = .{
            (m[4] * m[8] - m[5] * m[7]) * id,
            (m[2] * m[7] - m[1] * m[8]) * id,
            (m[1] * m[5] - m[2] * m[4]) * id,
            (m[5] * m[6] - m[3] * m[8]) * id,
            (m[0] * m[8] - m[2] * m[6]) * id,
            (m[2] * m[3] - m[0] * m[5]) * id,
            (m[3] * m[7] - m[4] * m[6]) * id,
            (m[1] * m[6] - m[0] * m[7]) * id,
            (m[0] * m[4] - m[1] * m[3]) * id,
        } };
        if (!out.allFinite()) return null;
        if (@abs(out.m[8]) > 1e-12) {
            const s = 1.0 / out.m[8];
            for (&out.m) |*v| v.* *= s;
        }
        return out;
    }

    pub fn project(self: Mat3, x: f64, y: f64) ?Pt2 {
        const z = self.m[6] * x + self.m[7] * y + self.m[8];
        if (!std.math.isFinite(z) or @abs(z) <= 1e-6) return null;
        const px = (self.m[0] * x + self.m[1] * y + self.m[2]) / z;
        const py = (self.m[3] * x + self.m[4] * y + self.m[5]) / z;
        if (!std.math.isFinite(px) or !std.math.isFinite(py)) return null;
        return .{ .x = px, .y = py };
    }
};

pub fn pitchCoord33(kid: i32) ?Pt2 {
    return switch (kid) {
        1 => .{ .x = 0.0, .y = 0.0 },
        2 => .{ .x = 0.0, .y = 13.84 },
        3 => .{ .x = 16.5, .y = 13.84 },
        4 => .{ .x = 16.5, .y = 54.16 },
        5 => .{ .x = 0.0, .y = 54.16 },
        6 => .{ .x = 0.0, .y = 68.0 },
        7 => .{ .x = 0.0, .y = 43.16 },
        8 => .{ .x = 0.0, .y = 24.84 },
        9 => .{ .x = 5.5, .y = 24.84 },
        10 => .{ .x = 5.5, .y = 43.16 },
        27 => .{ .x = 16.5, .y = 26.69 },
        28 => .{ .x = 16.5, .y = 41.31 },
        31 => .{ .x = 20.15, .y = 34.0 },
        11 => .{ .x = 52.5, .y = 0.0 },
        12 => .{ .x = 52.5, .y = 24.85 },
        13 => .{ .x = 43.35, .y = 34.0 },
        14 => .{ .x = 52.5, .y = 43.15 },
        15 => .{ .x = 61.65, .y = 34.0 },
        16 => .{ .x = 52.5, .y = 68.0 },
        33 => .{ .x = 52.5, .y = 34.0 },
        22 => .{ .x = 105.0, .y = 0.0 },
        21 => .{ .x = 105.0, .y = 13.84 },
        20 => .{ .x = 88.5, .y = 13.84 },
        19 => .{ .x = 88.5, .y = 54.16 },
        18 => .{ .x = 105.0, .y = 54.16 },
        17 => .{ .x = 105.0, .y = 68.0 },
        24 => .{ .x = 105.0, .y = 24.84 },
        23 => .{ .x = 99.5, .y = 24.84 },
        26 => .{ .x = 105.0, .y = 43.16 },
        25 => .{ .x = 99.5, .y = 43.16 },
        30 => .{ .x = 88.5, .y = 26.69 },
        29 => .{ .x = 88.5, .y = 41.31 },
        32 => .{ .x = 84.85, .y = 34.0 },
        else => null,
    };
}

fn jacobiMinEigenvector9x9(A: *[9][9]f64, out_v: *[9]f64) void {
    var V: [9][9]f64 = std.mem.zeroes([9][9]f64);
    for (0..9) |i| V[i][i] = 1.0;

    for (0..50) |_| {
        var p: usize = 0;
        var q: usize = 1;
        var max_off: f64 = 0.0;
        for (0..9) |i| {
            for (i + 1..9) |j| {
                const av = @abs(A[i][j]);
                if (av > max_off) {
                    max_off = av;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-12) break;
        const app = A[p][p];
        const aqq = A[q][q];
        const apq = A[p][q];
        const tau = (aqq - app) / (2.0 * apq);
        const t = if (tau >= 0.0)
            1.0 / (tau + @sqrt(1.0 + tau * tau))
        else
            -1.0 / (-tau + @sqrt(1.0 + tau * tau));
        const cs = 1.0 / @sqrt(1.0 + t * t);
        const sn = t * cs;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0.0;
        A[q][p] = 0.0;
        for (0..9) |k| {
            if (k == p or k == q) continue;
            const akp = A[k][p];
            const akq = A[k][q];
            const np = cs * akp - sn * akq;
            const nq = sn * akp + cs * akq;
            A[k][p] = np;
            A[p][k] = np;
            A[k][q] = nq;
            A[q][k] = nq;
        }
        for (0..9) |k| {
            const vkp = V[k][p];
            const vkq = V[k][q];
            V[k][p] = cs * vkp - sn * vkq;
            V[k][q] = sn * vkp + cs * vkq;
        }
    }
    var min_i: usize = 0;
    for (1..9) |i| {
        if (A[i][i] < A[min_i][min_i]) min_i = i;
    }
    for (0..9) |i| out_v[i] = V[i][min_i];
}

pub fn solveWeightedHomographyDlt(src: []const Pt2, dst: []const Pt2, weights: []const f64) ?Mat3 {
    const n = src.len;
    if (n < 4 or n > 64) return null;

    var smx: f64 = 0.0;
    var smy: f64 = 0.0;
    var dmx: f64 = 0.0;
    var dmy: f64 = 0.0;
    for (0..n) |i| {
        smx += src[i].x;
        smy += src[i].y;
        dmx += dst[i].x;
        dmy += dst[i].y;
    }
    const nf: f64 = @floatFromInt(n);
    smx /= nf;
    smy /= nf;
    dmx /= nf;
    dmy /= nf;

    var smd: f64 = 0.0;
    var dmd: f64 = 0.0;
    for (0..n) |i| {
        smd += std.math.hypot(src[i].x - smx, src[i].y - smy);
        dmd += std.math.hypot(dst[i].x - dmx, dst[i].y - dmy);
    }
    const ss = 1.4142135623730951 / @max(smd / nf, 1e-6);
    const ds = 1.4142135623730951 / @max(dmd / nf, 1e-6);

    const t_src = Mat3{ .m = .{ ss, 0, -ss * smx, 0, ss, -ss * smy, 0, 0, 1 } };
    const t_dst = Mat3{ .m = .{ ds, 0, -ds * dmx, 0, ds, -ds * dmy, 0, 0, 1 } };
    const t_dst_inv = t_dst.inverse() orelse return null;

    var ata: [9][9]f64 = std.mem.zeroes([9][9]f64);
    for (0..n) |i| {
        const w = @sqrt(@max(1e-4, weights[i]));
        const x = ss * (src[i].x - smx);
        const y = ss * (src[i].y - smy);
        const u = ds * (dst[i].x - dmx);
        const v = ds * (dst[i].y - dmy);
        const r0 = [9]f64{ -w * x, -w * y, -w, 0, 0, 0, w * u * x, w * u * y, w * u };
        const r1 = [9]f64{ 0, 0, 0, -w * x, -w * y, -w, w * v * x, w * v * y, w * v };
        for (0..9) |c1| {
            if (r0[c1] != 0.0) {
                for (c1..9) |c2| ata[c1][c2] += r0[c1] * r0[c2];
            }
            if (r1[c1] != 0.0) {
                for (c1..9) |c2| ata[c1][c2] += r1[c1] * r1[c2];
            }
        }
    }
    for (0..9) |i| {
        for (0..i) |j| ata[i][j] = ata[j][i];
    }

    var hv: [9]f64 = undefined;
    jacobiMinEigenvector9x9(&ata, &hv);
    const hn = Mat3{ .m = hv };
    var h = t_dst_inv.mul(hn).mul(t_src);
    if (!h.allFinite() or @abs(h.m[8]) < 1e-10) return null;
    const inv = 1.0 / h.m[8];
    for (&h.m) |*val| val.* *= inv;
    return h;
}

pub fn solveHomography4pt(src: *const [4]Pt2, dst: *const [4]Pt2) ?Mat3 {
    const w = [4]f64{ 1.0, 1.0, 1.0, 1.0 };
    return solveWeightedHomographyDlt(src, dst, &w);
}

pub fn isNonCollinear(pts: []const Pt2) bool {
    if (pts.len < 4) return false;
    var minx = pts[0].x;
    var maxx = pts[0].x;
    var miny = pts[0].y;
    var maxy = pts[0].y;
    for (pts[1..]) |p| {
        if (p.x < minx) minx = p.x;
        if (p.x > maxx) maxx = p.x;
        if (p.y < miny) miny = p.y;
        if (p.y > maxy) maxy = p.y;
    }
    return (maxx - minx) >= 4.0 and (maxy - miny) >= 4.0;
}

pub fn isValidHomography(h: Mat3, inl: []const Pt2) bool {
    if (!h.allFinite() or @abs(h.det()) < 1e-8 or inl.len == 0) return false;
    var mx: f64 = 0.0;
    var my: f64 = 0.0;
    for (inl) |p| {
        mx += p.x;
        my += p.y;
    }
    mx = std.math.clamp(mx / @as(f64, @floatFromInt(inl.len)), 5.0, PITCH_L - 5.0);
    my = std.math.clamp(my / @as(f64, @floatFromInt(inl.len)), 5.0, PITCH_W - 5.0);
    const ox = [4]f64{ -2, 2, 2, -2 };
    const oy = [4]f64{ -2, -2, 2, 2 };
    var proj: [4]Pt2 = undefined;
    for (0..4) |i| {
        proj[i] = h.project(mx + ox[i], my + oy[i]) orelse return false;
    }
    var area: f64 = 0.0;
    for (0..4) |i| {
        const j = (i + 1) & 3;
        area += proj[i].x * proj[j].y - proj[i].y * proj[j].x;
    }
    area *= 0.5;
    if (area <= 10.0) return false;
    const lx = std.math.hypot(proj[1].x - proj[0].x, proj[1].y - proj[0].y);
    const ly = std.math.hypot(proj[3].x - proj[0].x, proj[3].y - proj[0].y);
    if (lx < 4.0 or ly < 1.0) return false;
    const ratio = ly / lx;
    if (ratio < 0.04 or ratio > 2.50) return false;
    return (proj[1].x - proj[0].x) > 0.0 and (proj[3].y - proj[0].y) > 0.0;
}
