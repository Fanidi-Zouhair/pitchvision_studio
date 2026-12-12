#pragma once

#include "config.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pv {

struct Mat3 {
    double m[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};

    double& operator()(int r, int c) { return m[r * 3 + c]; }
    double operator()(int r, int c) const { return m[r * 3 + c]; }

    Mat3 operator*(const Mat3& o) const {
        Mat3 r{};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                r(i, j) = (*this)(i, 0) * o(0, j) + (*this)(i, 1) * o(1, j) + (*this)(i, 2) * o(2, j);
            }
        }
        return r;
    }

    double det() const {
        return m[0] * (m[4] * m[8] - m[5] * m[7])
             - m[1] * (m[3] * m[8] - m[5] * m[6])
             + m[2] * (m[3] * m[7] - m[4] * m[6]);
    }

    bool all_finite() const {
        for (double v : m) if (!std::isfinite(v)) return false;
        return true;
    }

    bool inverse(Mat3& out) const {
        double d = det();
        if (!std::isfinite(d) || std::abs(d) < 1e-12) return false;
        double id = 1.0 / d;
        out.m[0] = (m[4] * m[8] - m[5] * m[7]) * id;
        out.m[1] = (m[2] * m[7] - m[1] * m[8]) * id;
        out.m[2] = (m[1] * m[5] - m[2] * m[4]) * id;
        out.m[3] = (m[5] * m[6] - m[3] * m[8]) * id;
        out.m[4] = (m[0] * m[8] - m[2] * m[6]) * id;
        out.m[5] = (m[2] * m[3] - m[0] * m[5]) * id;
        out.m[6] = (m[3] * m[7] - m[4] * m[6]) * id;
        out.m[7] = (m[1] * m[6] - m[0] * m[7]) * id;
        out.m[8] = (m[0] * m[4] - m[1] * m[3]) * id;
        if (!out.all_finite()) return false;
        if (std::abs(out.m[8]) > 1e-12) {
            double s = 1.0 / out.m[8];
            for (double& v : out.m) v *= s;
        }
        return true;
    }
};

inline bool project_pt(const Mat3& h, double x, double y, double& ox, double& oy) {
    double z = h.m[6] * x + h.m[7] * y + h.m[8];
    if (!std::isfinite(z) || std::abs(z) <= 1e-6) return false;
    ox = (h.m[0] * x + h.m[1] * y + h.m[2]) / z;
    oy = (h.m[3] * x + h.m[4] * y + h.m[5]) / z;
    return std::isfinite(ox) && std::isfinite(oy);
}

inline const std::unordered_map<int, std::pair<double, double>>& pitch_coords_33() {
    static const std::unordered_map<int, std::pair<double, double>> c = {
        {1, {0.0, 0.0}}, {2, {0.0, 13.84}}, {3, {16.5, 13.84}}, {4, {16.5, 54.16}},
        {5, {0.0, 54.16}}, {6, {0.0, 68.0}}, {7, {0.0, 43.16}}, {8, {0.0, 24.84}},
        {9, {5.5, 24.84}}, {10, {5.5, 43.16}}, {27, {16.5, 26.69}}, {28, {16.5, 41.31}}, {31, {20.15, 34.0}},
        {11, {52.5, 0.0}}, {12, {52.5, 24.85}}, {13, {43.35, 34.0}}, {14, {52.5, 43.15}},
        {15, {61.65, 34.0}}, {16, {52.5, 68.0}}, {33, {52.5, 34.0}},
        {22, {105.0, 0.0}}, {21, {105.0, 13.84}}, {20, {88.5, 13.84}}, {19, {88.5, 54.16}},
        {18, {105.0, 54.16}}, {17, {105.0, 68.0}}, {24, {105.0, 24.84}}, {23, {99.5, 24.84}},
        {26, {105.0, 43.16}}, {25, {99.5, 43.16}}, {30, {88.5, 26.69}}, {29, {88.5, 41.31}}, {32, {84.85, 34.0}},
    };
    return c;
}

inline const std::unordered_map<int, std::pair<double, double>>& pitch_coords_39() {
    static const std::unordered_map<int, std::pair<double, double>> c = {
        {17, {0.0, 0.0}}, {16, {0.0, 13.84}}, {15, {0.0, 24.84}}, {12, {0.0, 43.16}}, {11, {0.0, 54.16}}, {10, {0.0, 68.0}},
        {36, {5.5, 24.84}}, {37, {5.5, 43.16}}, {31, {16.5, 13.84}}, {32, {16.5, 26.69}}, {34, {16.5, 41.31}}, {35, {16.5, 54.16}}, {33, {20.15, 34.0}},
        {18, {52.5, 0.0}}, {19, {52.5, 24.85}}, {21, {43.35, 34.0}}, {39, {52.5, 34.0}}, {20, {61.65, 34.0}}, {22, {52.5, 43.15}}, {9, {52.5, 68.0}},
        {1, {105.0, 0.0}}, {2, {105.0, 13.84}}, {3, {105.0, 24.84}}, {6, {105.0, 43.16}}, {7, {105.0, 54.16}}, {8, {105.0, 68.0}},
        {28, {99.5, 24.84}}, {29, {99.5, 43.16}}, {23, {88.5, 13.84}}, {24, {88.5, 26.69}}, {26, {88.5, 41.31}}, {27, {88.5, 54.16}}, {25, {84.85, 34.0}},
    };
    return c;
}

// Fast exact Jacobi symmetric eigendecomposition for 9x9 matrix (stack-only, 0 heap alloc!)
inline void jacobi_min_eigenvector_9x9(double A[9][9], double out_v[9]) {
    double V[9][9]{};
    for (int i = 0; i < 9; ++i) V[i][i] = 1.0;

    for (int sweep = 0; sweep < 50; ++sweep) {
        int p = 0, q = 1;
        double max_off = 0.0;
        for (int i = 0; i < 9; ++i) {
            for (int j = i + 1; j < 9; ++j) {
                double av = std::abs(A[i][j]);
                if (av > max_off) { max_off = av; p = i; q = j; }
            }
        }
        if (max_off < 1e-12) break;

        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0.0;
        A[q][p] = 0.0;
        for (int k = 0; k < 9; ++k) {
            if (k == p || k == q) continue;
            double akp = A[k][p], akq = A[k][q];
            A[k][p] = A[p][k] = c * akp - s * akq;
            A[k][q] = A[q][k] = s * akp + c * akq;
        }
        for (int k = 0; k < 9; ++k) {
            double vkp = V[k][p], vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }

    int min_i = 0;
    for (int i = 1; i < 9; ++i) {
        if (A[i][i] < A[min_i][min_i]) min_i = i;
    }
    for (int i = 0; i < 9; ++i) out_v[i] = V[i][min_i];
}

inline Mat3 normalize_points_2d(const std::pair<double, double>* pts, size_t n, std::vector<std::pair<double, double>>& out_n) {
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; ++i) { mx += pts[i].first; my += pts[i].second; }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);
    double md = 0.0;
    for (size_t i = 0; i < n; ++i) md += std::hypot(pts[i].first - mx, pts[i].second - my);
    md /= static_cast<double>(n);
    double scale = 1.4142135623730951 / std::max(md, 1e-6);
    out_n.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out_n[i] = {scale * (pts[i].first - mx), scale * (pts[i].second - my)};
    }
    return Mat3{{scale, 0, -scale * mx, 0, scale, -scale * my, 0, 0, 1}};
}

inline bool solve_weighted_homography_dlt(
    const std::pair<double, double>* src,
    const std::pair<double, double>* dst,
    const double* weights,
    size_t n,
    Mat3& out_h) {
    if (n < 4) return false;
    std::vector<std::pair<double, double>> src_n, dst_n;
    Mat3 t_src = normalize_points_2d(src, n, src_n);
    Mat3 t_dst = normalize_points_2d(dst, n, dst_n);
    Mat3 t_dst_inv;
    if (!t_dst.inverse(t_dst_inv)) return false;

    double ata[9][9]{};
    auto accum = [&](const double r[9]) {
        for (int c = 0; c < 9; ++c) {
            if (r[c] == 0.0) continue;
            for (int c2 = c; c2 < 9; ++c2) ata[c][c2] += r[c] * r[c2];
        }
    };

    for (size_t i = 0; i < n; ++i) {
        double w = std::sqrt(std::max(1e-4, weights[i]));
        double x = src_n[i].first, y = src_n[i].second;
        double u = dst_n[i].first, v = dst_n[i].second;
        double r0[9] = {-w * x, -w * y, -w, 0, 0, 0, w * u * x, w * u * y, w * u};
        double r1[9] = {0, 0, 0, -w * x, -w * y, -w, w * v * x, w * v * y, w * v};
        accum(r0);
        accum(r1);
    }
    for (int i = 0; i < 9; ++i) for (int j = 0; j < i; ++j) ata[i][j] = ata[j][i];

    double hvec[9];
    jacobi_min_eigenvector_9x9(ata, hvec);
    Mat3 hn{{hvec[0], hvec[1], hvec[2], hvec[3], hvec[4], hvec[5], hvec[6], hvec[7], hvec[8]}};
    Mat3 h = t_dst_inv * hn * t_src;
    if (!h.all_finite() || std::abs(h.m[8]) < 1e-10) return false;
    double inv = 1.0 / h.m[8];
    for (double& val : h.m) val *= inv;
    out_h = h;
    return true;
}

inline bool solve_homography_4pt(const std::pair<double, double> src[4], const std::pair<double, double> dst[4], Mat3& out_h) {
    static constexpr double w[4] = {1.0, 1.0, 1.0, 1.0};
    return solve_weighted_homography_dlt(src, dst, w, 4, out_h);
}

inline std::array<std::pair<double, double>, 4> screen_anchor_pts(size_t fw, size_t fh) {
    double w = static_cast<double>(fw), h = static_cast<double>(fh);
    return {{{0.22 * w, 0.30 * h}, {0.78 * w, 0.30 * h}, {0.78 * w, 0.78 * h}, {0.22 * w, 0.78 * h}}};
}

inline std::vector<std::array<double, 2>> convex_hull_2d(std::vector<std::array<double, 2>> pts) {
    if (pts.size() < 3) return pts;
    std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) {
        return a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const auto& a, const auto& b) {
        return std::abs(a[0] - b[0]) < 1e-6 && std::abs(a[1] - b[1]) < 1e-6;
    }), pts.end());
    if (pts.size() < 3) return pts;
    auto cross = [](const auto& o, const auto& a, const auto& b) {
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    };
    std::vector<std::array<double, 2>> lower, upper;
    for (const auto& p : pts) {
        while (lower.size() >= 2 && cross(lower[lower.size() - 2], lower.back(), p) <= 0.0) lower.pop_back();
        lower.push_back(p);
    }
    for (auto it = pts.rbegin(); it != pts.rend(); ++it) {
        while (upper.size() >= 2 && cross(upper[upper.size() - 2], upper.back(), *it) <= 0.0) upper.pop_back();
        upper.push_back(*it);
    }
    lower.pop_back();
    upper.pop_back();
    lower.insert(lower.end(), upper.begin(), upper.end());
    return lower;
}

struct HomographyInfo {
    const char* status = "N/A";
    size_t inliers = 0;
    double reproj_px = 0.0;
    std::vector<std::pair<double, double>> inlier_pitch;
};

class PitchHomography2D {
public:
    std::string schema;
    const std::unordered_map<int, std::pair<double, double>>* coords_map;
    float min_conf = 0.45f;
    float fallback_conf = 0.28f;
    double ransac_px_thresh = 22.0;
    double max_reproj_px = 26.0;
    size_t max_hold_frames = 16;
    bool has_h = false;
    Mat3 h_p2i;
    Mat3 h_i2p;
    std::vector<std::pair<double, double>> last_inlier_pitch = {{52.5, 34.0}};
    size_t hold_count = 0;
    std::vector<std::pair<double, double>> pitch_grid;

    explicit PitchHomography2D(const std::string& sch) : schema(sch) {
        coords_map = (schema == "native33") ? &pitch_coords_33() : &pitch_coords_39();
        pitch_grid.reserve(28 * 20);
        for (int iy = 0; iy < 20; ++iy) {
            double y = (iy / 19.0) * PITCH_W;
            for (int ix = 0; ix < 28; ++ix) {
                double x = (ix / 27.0) * PITCH_L;
                pitch_grid.emplace_back(x, y);
            }
        }
    }

    void reset() { has_h = false; hold_count = 0; }

    struct PtItem { int id; double ix, iy, conf; };

    static bool is_non_collinear(const std::pair<double, double>* pts, size_t n) {
        if (n < 4) return false;
        double minx = pts[0].first, maxx = pts[0].first, miny = pts[0].second, maxy = pts[0].second;
        for (size_t i = 1; i < n; ++i) {
            minx = std::min(minx, pts[i].first); maxx = std::max(maxx, pts[i].first);
            miny = std::min(miny, pts[i].second); maxy = std::max(maxy, pts[i].second);
        }
        return (maxx - minx) >= 4.0 && (maxy - miny) >= 4.0;
    }

    static bool is_valid_homography(const Mat3& h, const std::vector<std::pair<double, double>>& inl) {
        if (!h.all_finite() || std::abs(h.det()) < 1e-8 || inl.empty()) return false;
        double mx = 0, my = 0;
        for (const auto& p : inl) { mx += p.first; my += p.second; }
        mx = std::clamp(mx / inl.size(), 5.0, static_cast<double>(PITCH_L) - 5.0);
        my = std::clamp(my / inl.size(), 5.0, static_cast<double>(PITCH_W) - 5.0);
        double px[4], py[4];
        const double ox[4] = {-2, 2, 2, -2}, oy[4] = {-2, -2, 2, 2};
        for (int i = 0; i < 4; ++i) {
            if (!project_pt(h, mx + ox[i], my + oy[i], px[i], py[i])) return false;
        }
        double area = 0.0;
        for (int i = 0; i < 4; ++i) {
            int j = (i + 1) & 3;
            area += px[i] * py[j] - py[i] * px[j];
        }
        area *= 0.5;
        if (area <= 10.0) return false;
        double lx = std::hypot(px[1] - px[0], py[1] - py[0]);
        double ly = std::hypot(px[3] - px[0], py[3] - py[0]);
        if (lx < 4.0 || ly < 1.0) return false;
        double ratio = ly / lx;
        if (ratio < 0.04 || ratio > 2.50) return false;
        return (px[1] - px[0]) > 0.0 && (py[3] - py[0]) > 0.0;
    }

    std::vector<PtItem> filter_spatial_outliers(const std::vector<PtItem>& input) const {
        std::vector<PtItem> pts = input;
        size_t ln = 0, rn = 0;
        for (const auto& p : pts) {
            double px = coords_map->at(p.id).first;
            if (px < 35.0) ++ln;
            else if (px > 70.0) ++rn;
        }
        if (ln >= 4 && rn > 0 && rn <= 2) {
            pts.erase(std::remove_if(pts.begin(), pts.end(), [&](const PtItem& p) { return coords_map->at(p.id).first > 70.0; }), pts.end());
        } else if (rn >= 4 && ln > 0 && ln <= 2) {
            pts.erase(std::remove_if(pts.begin(), pts.end(), [&](const PtItem& p) { return coords_map->at(p.id).first < 35.0; }), pts.end());
        }
        while (pts.size() >= 5) {
            size_t m = pts.size();
            std::vector<size_t> viol(m, 0);
            for (size_t i = 0; i < m; ++i) {
                auto pi = coords_map->at(pts[i].id);
                for (size_t j = 0; j < m; ++j) {
                    auto pj = coords_map->at(pts[j].id);
                    double dpx = pj.first - pi.first, dpy = pj.second - pi.second;
                    double dix = pts[j].ix - pts[i].ix, diy = pts[j].iy - pts[i].iy;
                    if ((std::abs(dpy) <= 15.0 && dpx > 10.0 && dix < -18.0) ||
                        (std::abs(dpx) <= 12.0 && dpy > 10.0 && diy < -18.0)) {
                        ++viol[i]; ++viol[j];
                    }
                }
            }
            size_t worst = 0;
            for (size_t i = 1; i < m; ++i) if (viol[i] > viol[worst]) worst = i;
            if (viol[worst] == 0) break;
            pts.erase(pts.begin() + static_cast<ptrdiff_t>(worst));
        }
        return pts;
    }

    static Mat3 refine_huber_irls(
        const Mat3& h_init,
        const std::vector<std::pair<double, double>>& p_in,
        const std::vector<std::pair<double, double>>& i_in,
        const std::vector<double>& c_in,
        double px_scale) {
        size_t n = p_in.size();
        if (n <= 4) return h_init;
        std::vector<double> base_w(n), errs(n), w_tot(n);
        double w_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            base_w[i] = std::pow(std::clamp(c_in[i], 0.25, 1.0), 1.6);
            w_sum += base_w[i];
        }
        double delta = std::max(4.0, 7.5 * px_scale);

        auto eval = [&](const Mat3& hm) -> double {
            double acc = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double px, py;
                double e = project_pt(hm, p_in[i].first, p_in[i].second, px, py)
                               ? std::hypot(px - i_in[i].first, py - i_in[i].second)
                               : 1e6;
                errs[i] = e;
                acc += e * base_w[i];
            }
            return acc / std::max(1e-9, w_sum);
        };

        Mat3 best = h_init;
        double best_e = eval(best);
        for (int it = 0; it < 4; ++it) {
            for (size_t i = 0; i < n; ++i) {
                double hw = (errs[i] <= delta) ? 1.0 : (delta / std::max(1e-6, errs[i]));
                w_tot[i] = base_w[i] * hw;
            }
            Mat3 cand;
            if (!solve_weighted_homography_dlt(p_in.data(), i_in.data(), w_tot.data(), n, cand)) break;
            if (!is_valid_homography(cand, p_in)) break;
            double e = eval(cand);
            if (e < best_e - 1e-3) { best_e = e; best = cand; }
            else break;
        }
        return best;
    }

    bool solve_single(const std::vector<PtItem>& raw_pts, double r_thr, double max_err, double px_scale,
                      Mat3& out_h, size_t& out_inl, double& out_rpx, std::vector<std::pair<double, double>>& out_p_inl) const {
        auto valid = filter_spatial_outliers(raw_pts);
        size_t n = valid.size();
        if (n < 4) return false;

        std::vector<std::pair<double, double>> p_pts(n), i_pts(n);
        std::vector<double> confs(n);
        for (size_t i = 0; i < n; ++i) {
            p_pts[i] = coords_map->at(valid[i].id);
            i_pts[i] = {valid[i].ix, valid[i].iy};
            confs[i] = valid[i].conf;
        }
        if (!is_non_collinear(p_pts.data(), n)) return false;

        size_t min_req = (n <= 5) ? 4 : std::min<size_t>(6, std::max<size_t>(4, static_cast<size_t>(std::ceil(n * 0.35))));
        std::vector<std::pair<double, size_t>> cfgs = {{r_thr, min_req}};
        if (n >= 7) cfgs.emplace_back(std::max(r_thr * 1.65, 34.0 * px_scale), std::max<size_t>(6, min_req));

        bool found = false;
        Mat3 h_cand;
        std::vector<uint8_t> inl_mask(n, 0);
        size_t best_inl = 0;
        std::mt19937 rng(42);

        for (const auto& [thr, mreq] : cfgs) {
            double thr_sq = thr * thr;
            double best_score = -1e18;
            int max_iters = (n == 4) ? 1 : 160;
            std::vector<uint8_t> cur_mask(n);
            std::vector<std::pair<double, double>> inl_p;
            inl_p.reserve(n);

            for (int it = 0; it < max_iters; ++it) {
                size_t s[4];
                if (n == 4) { s[0] = 0; s[1] = 1; s[2] = 2; s[3] = 3; }
                else {
                    for (int k = 0; k < 4; ++k) {
                        bool dup;
                        do {
                            s[k] = rng() % n;
                            dup = false;
                            for (int j = 0; j < k; ++j) if (s[j] == s[k]) dup = true;
                        } while (dup);
                    }
                }
                std::pair<double, double> ss[4] = {p_pts[s[0]], p_pts[s[1]], p_pts[s[2]], p_pts[s[3]]};
                std::pair<double, double> sd[4] = {i_pts[s[0]], i_pts[s[1]], i_pts[s[2]], i_pts[s[3]]};
                if (!is_non_collinear(ss, 4)) continue;
                Mat3 ht;
                if (!solve_homography_4pt(ss, sd, ht)) continue;

                inl_p.clear();
                size_t ni = 0;
                double sc = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    double px, py;
                    if (project_pt(ht, p_pts[i].first, p_pts[i].second, px, py)) {
                        double dx = px - i_pts[i].first, dy = py - i_pts[i].second;
                        double d2 = dx * dx + dy * dy;
                        if (d2 <= thr_sq) {
                            cur_mask[i] = 1;
                            ++ni;
                            inl_p.push_back(p_pts[i]);
                            sc += 1.0 - 0.5 * (d2 / thr_sq);
                        } else cur_mask[i] = 0;
                    } else cur_mask[i] = 0;
                }
                if (ni >= mreq && sc > best_score && is_non_collinear(inl_p.data(), inl_p.size()) && is_valid_homography(ht, inl_p)) {
                    best_score = sc;
                    h_cand = ht;
                    inl_mask = cur_mask;
                    best_inl = ni;
                    found = true;
                    if (ni == n && sc > n * 0.92) break;
                }
            }
            if (found) break;
        }
        if (!found) return false;

        std::vector<std::pair<double, double>> p_in, i_in;
        std::vector<double> c_in;
        for (size_t i = 0; i < n; ++i) {
            if (inl_mask[i]) { p_in.push_back(p_pts[i]); i_in.push_back(i_pts[i]); c_in.push_back(confs[i]); }
        }
        h_cand = refine_huber_irls(h_cand, p_in, i_in, c_in, px_scale);

        if (n > best_inl) {
            double exp_thr = std::min(r_thr, 18.0 * px_scale);
            std::vector<std::pair<double, double>> ep, ei;
            std::vector<double> ec;
            for (size_t i = 0; i < n; ++i) {
                double px, py;
                if (project_pt(h_cand, p_pts[i].first, p_pts[i].second, px, py) &&
                    std::hypot(px - i_pts[i].first, py - i_pts[i].second) <= exp_thr) {
                    ep.push_back(p_pts[i]); ei.push_back(i_pts[i]); ec.push_back(confs[i]);
                }
            }
            if (ep.size() > best_inl && is_non_collinear(ep.data(), ep.size())) {
                Mat3 h_exp = refine_huber_irls(h_cand, ep, ei, ec, px_scale);
                if (is_valid_homography(h_exp, ep)) {
                    h_cand = h_exp;
                    p_in = std::move(ep);
                    i_in = std::move(ei);
                    best_inl = p_in.size();
                }
            }
        }

        double err_sum = 0.0;
        for (size_t i = 0; i < p_in.size(); ++i) {
            double px, py;
            if (!project_pt(h_cand, p_in[i].first, p_in[i].second, px, py)) return false;
            err_sum += std::hypot(px - i_in[i].first, py - i_in[i].second);
        }
        double rpx = err_sum / static_cast<double>(p_in.size());
        if (rpx > std::max(max_err, 30.0 * px_scale)) return false;

        out_h = h_cand;
        out_inl = best_inl;
        out_rpx = rpx;
        out_p_inl = std::move(p_in);
        return true;
    }

    static std::vector<PtItem> apply_remap(const std::vector<PtItem>& raw_valid,
                                           const std::vector<std::pair<int, int>>& remap) {
        if (remap.empty()) return raw_valid;
        std::unordered_map<int, int> rmap;
        for (const auto& [k, v] : remap) rmap[k] = v;
        std::unordered_map<int, bool> used;
        std::vector<PtItem> out;
        out.reserve(raw_valid.size());
        for (const auto& p : raw_valid) {
            if (!rmap.count(p.id)) {
                used[p.id] = true;
                out.push_back(p);
            }
        }
        for (const auto& p : raw_valid) {
            auto it = rmap.find(p.id);
            if (it != rmap.end() && !used[it->second]) {
                used[it->second] = true;
                out.push_back({it->second, p.ix, p.iy, p.conf});
            }
        }
        return out;
    }

    HomographyInfo update(const KptMap& kpts, size_t fw, size_t fh, const Mat3* h_step_flow) {
        double px_scale = static_cast<double>(std::max(fw, fh)) / 1920.0;
        double r_thr = ransac_px_thresh * px_scale;
        double max_err = max_reproj_px * px_scale;

        std::vector<PtItem> raw;
        raw.reserve(kpts.size());
        for (const auto& [kid, kv] : kpts) {
            if (coords_map->count(kid) && kv.conf >= min_conf) raw.push_back({kid, kv.x, kv.y, kv.conf});
        }
        if (raw.size() < 4) {
            raw.clear();
            for (const auto& [kid, kv] : kpts) {
                if (coords_map->count(kid) && kv.conf >= fallback_conf) raw.push_back({kid, kv.x, kv.y, kv.conf});
            }
        }

        if (raw.size() >= 4) {
            // Rust-ported multi-hypothesis remap + score-ranked selection
            struct Hyp { const char* name; std::vector<std::pair<int, int>> remap; };
            std::vector<Hyp> hyps;
            if (schema == "native33") {
                hyps.push_back({"raw", {}});
            } else {
                hyps.push_back({"raw", {}});
                hyps.push_back({"arc_left_fix", {{26, 33}, {25, 33}}});
                hyps.push_back({"center_from_right", {{1, 18}, {2, 19}, {23, 21}, {27, 22}, {8, 9}, {26, 33}, {25, 33}}});
                hyps.push_back({"center_from_left", {{17, 18}, {16, 19}, {31, 20}, {35, 22}, {10, 9}, {34, 25}, {33, 25}}});
            }

            bool has_best = false;
            Mat3 best_h;
            size_t best_inl = 0;
            double best_rpx = 0.0;
            double best_score = -1e18;
            std::vector<std::pair<double, double>> best_p_inl;

            for (const auto& hyp : hyps) {
                auto cand = apply_remap(raw, hyp.remap);
                Mat3 h;
                size_t inl = 0;
                double rpx = 0.0;
                std::vector<std::pair<double, double>> p_inl;
                if (solve_single(cand, r_thr, max_err, px_scale, h, inl, rpx, p_inl)) {
                    double sc = static_cast<double>(inl) * 100.0 - rpx * 1.5 + (std::string(hyp.name) == "raw" ? 15.0 : 0.0);
                    if (!has_best || sc > best_score) {
                        has_best = true;
                        best_h = h;
                        best_inl = inl;
                        best_rpx = rpx;
                        best_score = sc;
                        best_p_inl = std::move(p_inl);
                    }
                }
            }
            if (has_best) {
                Mat3 inv;
                if (best_h.inverse(inv)) {
                    has_h = true;
                    h_p2i = best_h;
                    h_i2p = inv;
                    last_inlier_pitch = best_p_inl;
                    hold_count = 0;
                    return {"OK", best_inl, best_rpx, std::move(best_p_inl)};
                }
            }
        }

        if (has_h && hold_count < max_hold_frames) {
            ++hold_count;
            if (h_step_flow) {
                Mat3 hb = (*h_step_flow) * h_p2i;
                if (std::abs(hb.m[8]) > 1e-10) {
                    double s = 1.0 / hb.m[8];
                    for (double& v : hb.m) v *= s;
                    Mat3 inv;
                    if (is_valid_homography(hb, last_inlier_pitch) && hb.inverse(inv)) {
                        // Temporal-prior keypoint verification & refinement
                        double agree_thr = 28.0 * px_scale;
                        std::vector<std::pair<double, double>> ap, ai;
                        std::vector<double> ac;
                        double err_sum = 0.0;
                        for (const auto& [kid, kv] : kpts) {
                            auto cit = coords_map->find(kid);
                            if (cit == coords_map->end() || kv.conf < fallback_conf) continue;
                            double px, py;
                            if (project_pt(hb, cit->second.first, cit->second.second, px, py)) {
                                double e = std::hypot(px - kv.x, py - kv.y);
                                if (e <= agree_thr) {
                                    ap.push_back(cit->second);
                                    ai.emplace_back(kv.x, kv.y);
                                    ac.push_back(kv.conf);
                                    err_sum += e;
                                }
                            }
                        }
                        if (ap.size() >= 4 && is_non_collinear(ap.data(), ap.size())) {
                            Mat3 hr = refine_huber_irls(hb, ap, ai, ac, px_scale);
                            Mat3 hr_inv;
                            if (is_valid_homography(hr, ap) && hr.inverse(hr_inv)) {
                                h_p2i = hr;
                                h_i2p = hr_inv;
                                last_inlier_pitch = ap;
                                hold_count = 0;
                                return {"OK", ap.size(), err_sum / static_cast<double>(ap.size()), std::move(ap)};
                            }
                        }
                        h_p2i = hb;
                        h_i2p = inv;
                        size_t ok_limit = (ap.size() >= 2) ? 10 : 6;
                        return {hold_count <= ok_limit ? "OK" : "HOLD", ap.size(), ap.empty() ? 0.0 : err_sum / static_cast<double>(ap.size()), {}};
                    }
                }
            }
            return {"HOLD", 0, 0.0, {}};
        }

        reset();
        return {"N/A", 0, 0.0, {}};
    }
};

// Simple sparse Lucas-Kanade optical-flow bridge on strided grayscale frames
inline bool estimate_camera_flow_homography(
    const uint8_t* prev, const uint8_t* curr, size_t gw, size_t gh,
    double scale_x, double scale_y, Mat3& out_h) {
    if (gw < 32 || gh < 24) return false;
    struct Corner { double x, y; float score; };
    std::vector<Corner> corners;
    for (size_t y = 8; y + 8 < gh; y += 6) {
        for (size_t x = 8; x + 8 < gw; x += 6) {
            float sxx = 0, syy = 0, sxy = 0;
            for (int dy = -3; dy <= 3; ++dy) {
                size_t yy = y + dy;
                for (int dx = -3; dx <= 3; ++dx) {
                    size_t xx = x + dx;
                    float gx = static_cast<float>(prev[yy * gw + xx + 1]) - static_cast<float>(prev[yy * gw + xx - 1]);
                    float gy = static_cast<float>(prev[(yy + 1) * gw + xx]) - static_cast<float>(prev[(yy - 1) * gw + xx]);
                    sxx += gx * gx; syy += gy * gy; sxy += gx * gy;
                }
            }
            float tr = sxx + syy;
            float disc = std::sqrt(std::max(0.0f, tr * tr * 0.25f - (sxx * syy - sxy * sxy)));
            float lmin = tr * 0.5f - disc;
            if (lmin > 500.0f) corners.push_back({static_cast<double>(x), static_cast<double>(y), lmin});
        }
    }
    if (corners.size() < 10) return false;
    std::sort(corners.begin(), corners.end(), [](const Corner& a, const Corner& b) { return a.score > b.score; });

    std::vector<std::pair<double, double>> sel;
    for (const auto& c : corners) {
        bool close = false;
        for (const auto& s : sel) if (std::hypot(c.x - s.first, c.y - s.second) < 10.0) { close = true; break; }
        if (!close) {
            sel.emplace_back(c.x, c.y);
            if (sel.size() >= 64) break;
        }
    }
    if (sel.size() < 10) return false;

    // Build 2x downsampled coarse pyramid level for fast-pan optical flow capture
    size_t cw = gw / 2, ch = gh / 2;
    std::vector<uint8_t> prev2(cw * ch), curr2(cw * ch);
    for (size_t y = 0; y < ch; ++y) {
        for (size_t x = 0; x < cw; ++x) {
            size_t r0 = (2 * y) * gw + 2 * x;
            size_t r1 = (2 * y + 1) * gw + 2 * x;
            prev2[y * cw + x] = static_cast<uint8_t>((int(prev[r0]) + prev[r0 + 1] + prev[r1] + prev[r1 + 1]) >> 2);
            curr2[y * cw + x] = static_cast<uint8_t>((int(curr[r0]) + curr[r0 + 1] + curr[r1] + curr[r1 + 1]) >> 2);
        }
    }

    auto sample_lvl = [](const uint8_t* img, size_t w, size_t h, double x, double y) -> double {
        x = std::clamp(x, 0.0, static_cast<double>(w - 1));
        y = std::clamp(y, 0.0, static_cast<double>(h - 1));
        size_t x0 = static_cast<size_t>(x), y0 = static_cast<size_t>(y);
        size_t x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
        double fx = x - x0, fy = y - y0;
        double top = img[y0 * w + x0] * (1.0 - fx) + img[y0 * w + x1] * fx;
        double bot = img[y1 * w + x0] * (1.0 - fx) + img[y1 * w + x1] * fx;
        return top * (1.0 - fy) + bot * fy;
    };

    auto lk_lvl = [&](const uint8_t* i0, const uint8_t* i1, size_t w, size_t h,
                      double x0, double y0, double ivx, double ivy, double max_disp,
                      double& ovx, double& ovy) -> bool {
        double gxx = 0, gyy = 0, gxy = 0;
        double gxs[121], gys[121], i0s[121];
        int k = 0;
        for (int dy = -5; dy <= 5; ++dy) {
            for (int dx = -5; dx <= 5; ++dx) {
                double px = x0 + dx, py = y0 + dy;
                if (px < 1.0 || py < 1.0 || px >= w - 2 || py >= h - 2) return false;
                double gx = 0.5 * (sample_lvl(i0, w, h, px + 1, py) - sample_lvl(i0, w, h, px - 1, py));
                double gy = 0.5 * (sample_lvl(i0, w, h, px, py + 1) - sample_lvl(i0, w, h, px, py - 1));
                gxx += gx * gx; gyy += gy * gy; gxy += gx * gy;
                gxs[k] = gx; gys[k] = gy; i0s[k] = sample_lvl(i0, w, h, px, py);
                ++k;
            }
        }
        double det = gxx * gyy - gxy * gxy;
        if (det < 1e-2) return false;
        double idet = 1.0 / det;
        double vx = ivx, vy = ivy;
        for (int it = 0; it < 8; ++it) {
            double bx = 0, by = 0;
            k = 0;
            for (int dy = -5; dy <= 5; ++dy) {
                for (int dx = -5; dx <= 5; ++dx) {
                    double qx = x0 + dx + vx, qy = y0 + dy + vy;
                    if (qx < 0 || qy < 0 || qx >= w - 1 || qy >= h - 1) return false;
                    double d = sample_lvl(i1, w, h, qx, qy) - i0s[k];
                    bx -= gxs[k] * d;
                    by -= gys[k] * d;
                    ++k;
                }
            }
            double dvx = (gyy * bx - gxy * by) * idet;
            double dvy = (-gxy * bx + gxx * by) * idet;
            vx += dvx; vy += dvy;
            if (std::hypot(dvx, dvy) < 0.03) break;
            if (std::hypot(vx, vy) > max_disp) return false;
        }
        ovx = vx; ovy = vy;
        return true;
    };

    auto lk = [&](const uint8_t* i0, const uint8_t* i1, const uint8_t* c0, const uint8_t* c1,
                  double x0, double y0, double& ox, double& oy) -> bool {
        double cvx = 0.0, cvy = 0.0;
        if (cw >= 16 && ch >= 12) {
            if (!lk_lvl(c0, c1, cw, ch, x0 * 0.5, y0 * 0.5, 0.0, 0.0, 18.0, cvx, cvy)) {
                cvx = 0.0; cvy = 0.0;
            }
        }
        double vx = 0.0, vy = 0.0;
        if (!lk_lvl(i0, i1, gw, gh, x0, y0, cvx * 2.0, cvy * 2.0, 36.0, vx, vy)) return false;
        ox = x0 + vx; oy = y0 + vy;
        return true;
    };

    double isx = 1.0 / scale_x, isy = 1.0 / scale_y;
    std::vector<std::pair<double, double>> p0, p1;
    for (const auto& [x0, y0] : sel) {
        double x1, y1, xb, yb;
        if (lk(prev, curr, prev2.data(), curr2.data(), x0, y0, x1, y1) &&
            lk(curr, prev, curr2.data(), prev2.data(), x1, y1, xb, yb) &&
            std::hypot(x0 - xb, y0 - yb) < 2.0) {
            p0.emplace_back(x0 * isx, y0 * isy);
            p1.emplace_back(x1 * isx, y1 * isy);
        }
    }
    if (p0.size() < 8) return false;

    std::mt19937 rng(7);
    size_t n = p0.size();
    size_t best_inl = 0;
    std::vector<uint8_t> best_mask(n, 0);
    for (int it = 0; it < 80; ++it) {
        size_t s[4];
        for (int k = 0; k < 4; ++k) {
            bool dup;
            do {
                s[k] = rng() % n; dup = false;
                for (int j = 0; j < k; ++j) if (s[j] == s[k]) dup = true;
            } while (dup);
        }
        std::pair<double, double> ss[4] = {p0[s[0]], p0[s[1]], p0[s[2]], p0[s[3]]};
        std::pair<double, double> sd[4] = {p1[s[0]], p1[s[1]], p1[s[2]], p1[s[3]]};
        Mat3 ht;
        if (!solve_homography_4pt(ss, sd, ht)) continue;
        std::vector<uint8_t> cm(n, 0);
        size_t inl = 0;
        for (size_t i = 0; i < n; ++i) {
            double px, py;
            if (project_pt(ht, p0[i].first, p0[i].second, px, py) && std::hypot(px - p1[i].first, py - p1[i].second) <= 3.5) {
                cm[i] = 1; ++inl;
            }
        }
        if (inl > best_inl) { best_inl = inl; best_mask = std::move(cm); }
    }
    if (best_inl < 8) return false;
    std::vector<std::pair<double, double>> si, di;
    for (size_t i = 0; i < n; ++i) if (best_mask[i]) { si.push_back(p0[i]); di.push_back(p1[i]); }
    std::vector<double> w(si.size(), 1.0);
    return solve_weighted_homography_dlt(si.data(), di.data(), w.data(), si.size(), out_h);
}

} // namespace pv
