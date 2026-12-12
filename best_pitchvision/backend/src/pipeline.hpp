#pragma once

#include "bounded_queue.hpp"
#include "config.hpp"
#include "homography.hpp"
#include "json.hpp"
#include "pitch_detector.hpp"
#include "player_detector.hpp"
#include "team_classifier.hpp"
#include "types.hpp"
#include "video_stream.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace pv {

inline const std::vector<std::vector<std::pair<double, double>>>& fifa_wireframe_polylines() {
    static const std::vector<std::vector<std::pair<double, double>>> pls = [] {
        std::vector<std::vector<std::pair<double, double>>> out;
        struct Seg { double x1, y1, x2, y2; };
        const Seg segs[] = {
            {0, 0, 105, 0}, {105, 0, 105, 68}, {105, 68, 0, 68}, {0, 68, 0, 0}, {52.5, 0, 52.5, 68},
            {0, 13.84, 16.5, 13.84}, {16.5, 13.84, 16.5, 54.16}, {16.5, 54.16, 0, 54.16},
            {0, 24.84, 5.5, 24.84}, {5.5, 24.84, 5.5, 43.16}, {5.5, 43.16, 0, 43.16},
            {105, 13.84, 88.5, 13.84}, {88.5, 13.84, 88.5, 54.16}, {88.5, 54.16, 105, 54.16},
            {105, 24.84, 99.5, 24.84}, {99.5, 24.84, 99.5, 43.16}, {99.5, 43.16, 105, 43.16},
        };
        for (const auto& s : segs) {
            std::vector<std::pair<double, double>> pl;
            for (int i = 0; i < 8; ++i) {
                double t = i / 7.0;
                pl.emplace_back(s.x1 + (s.x2 - s.x1) * t, s.y1 + (s.y2 - s.y1) * t);
            }
            out.push_back(std::move(pl));
        }
        constexpr double PI = 3.14159265358979323846;
        std::vector<std::pair<double, double>> cc;
        for (int i = 0; i < 49; ++i) {
            double a = (i / 48.0) * 2.0 * PI;
            cc.emplace_back(52.5 + 9.15 * std::cos(a), 34.0 + 9.15 * std::sin(a));
        }
        out.push_back(std::move(cc));

        double ha = std::acos(5.5 / 9.15);
        std::vector<std::pair<double, double>> la, ra;
        for (int i = 0; i < 21; ++i) {
            double t = i / 20.0;
            double al = -ha + t * 2.0 * ha;
            la.emplace_back(11.0 + 9.15 * std::cos(al), 34.0 + 9.15 * std::sin(al));
            double ar = PI - ha + t * 2.0 * ha;
            ra.emplace_back(94.0 + 9.15 * std::cos(ar), 34.0 + 9.15 * std::sin(ar));
        }
        out.push_back(std::move(la));
        out.push_back(std::move(ra));

        const std::pair<double, double> spots[] = {{52.5, 34.0}, {11.0, 34.0}, {94.0, 34.0}};
        for (const auto& [sx, sy] : spots) {
            double d = 0.55;
            out.push_back({{sx - d, sy}, {sx, sy - d}, {sx + d, sy}, {sx, sy + d}, {sx - d, sy}});
        }
        return out;
    }();
    return pls;
}

inline void write_json_escaped(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(c)); }
        else if (c == '\n') out.append("\\n");
        else if (c == '\r') out.append("\\r");
        else if (c == '\t') out.append("\\t");
        else out.push_back(static_cast<char>(c));
    }
    out.push_back('"');
}

// Fast direct string-buffer JSON writer (avoids constructing millions of DOM nodes!)
inline std::string serialize_analysis_result_fast(const AnalysisResult& r) {
    std::string out;
    out.reserve(r.timeline.size() * 2048 + 4096);
    char buf[1024];

    out.append("{\"video\":");
    write_json_escaped(out, r.video);
    out.append(",\"schema\":");
    write_json_escaped(out, r.schema);
    out.append(",\"player_model\":");
    if (r.has_player_model) write_json_escaped(out, r.player_model);
    else out.append("null");

    int n = std::snprintf(
        buf, sizeof(buf),
        ",\"width\":%zu,\"height\":%zu,\"fps\":%.6g,\"total_frames\":%zu,\"elapsed_sec\":%.2f,\"avg_fps\":%.1f",
        r.width, r.height, r.fps, r.total_frames, r.elapsed_sec, r.avg_fps);
    out.append(buf, static_cast<size_t>(n));

    const auto& tm = r.timings;
    n = std::snprintf(
        buf, sizeof(buf),
        ",\"timings\":{\"stage1_sec\":%.2f,\"decode\":{\"total_sec\":%.2f,\"ms_per_frame\":%.2f,\"fps\":%.1f},"
        "\"keypoints\":{\"frames\":%zu,\"latency_ms\":%.1f,\"ms_per_frame\":%.2f,\"fps\":%.1f,\"span_sec\":%.2f},"
        "\"players\":{\"frames\":%zu,\"latency_ms\":%.1f,\"ms_per_frame\":%.2f,\"fps\":%.1f,\"span_sec\":%.2f},"
        "\"post_sec\":%.2f,\"post_ms_per_frame\":%.2f,\"total_sec\":%.2f,\"total_ms_per_frame\":%.2f}",
        tm.stage1_sec, tm.decode.total_sec, tm.decode.ms_per_frame, tm.decode.fps,
        tm.keypoints.frames, tm.keypoints.latency_ms, tm.keypoints.ms_per_frame, tm.keypoints.fps, tm.keypoints.span_sec,
        tm.players.frames, tm.players.latency_ms, tm.players.ms_per_frame, tm.players.fps, tm.players.span_sec,
        tm.post_sec, tm.post_ms_per_frame, tm.total_sec, tm.total_ms_per_frame);
    out.append(buf, static_cast<size_t>(n));

    out.append(",\"timeline\":[");
    for (size_t i = 0; i < r.timeline.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& f = r.timeline[i];
        n = std::snprintf(buf, sizeof(buf),
                          "{\"frame\":%zu,\"t\":%.4f,\"radar_status\":\"%s\",\"inliers\":%zu,\"reproj_px\":%.2f,\"kpts_img\":[",
                          f.frame, f.t, f.radar_status.c_str(), f.inliers, f.reproj_px);
        out.append(buf, static_cast<size_t>(n));

        for (size_t j = 0; j < f.kpts_img.size(); ++j) {
            if (j > 0) out.push_back(',');
            const auto& k = f.kpts_img[j];
            n = std::snprintf(buf, sizeof(buf), "[%d,%.4f,%.4f,%.2f,%d]", k.id, k.nx, k.ny, k.conf, k.ok);
            out.append(buf, static_cast<size_t>(n));
        }

        out.append("],\"kpts_2d\":[");
        for (size_t j = 0; j < f.kpts_2d.size(); ++j) {
            if (j > 0) out.push_back(',');
            const auto& k = f.kpts_2d[j];
            n = std::snprintf(buf, sizeof(buf), "[%.2f,%.2f,%.2f]", k[0], k[1], k[2]);
            out.append(buf, static_cast<size_t>(n));
        }

        out.append("],\"fov\":[");
        for (size_t j = 0; j < f.fov.size(); ++j) {
            if (j > 0) out.push_back(',');
            n = std::snprintf(buf, sizeof(buf), "[%.2f,%.2f]", f.fov[j][0], f.fov[j][1]);
            out.append(buf, static_cast<size_t>(n));
        }

        out.append("],\"wireframe\":[");
        for (size_t j = 0; j < f.wireframe.size(); ++j) {
            if (j > 0) out.push_back(',');
            out.push_back('[');
            const auto& pl = f.wireframe[j];
            for (size_t k = 0; k < pl.size(); ++k) {
                if (k > 0) out.push_back(',');
                n = std::snprintf(buf, sizeof(buf), "[%.4f,%.4f]", pl[k][0], pl[k][1]);
                out.append(buf, static_cast<size_t>(n));
            }
            out.push_back(']');
        }

        out.append("],\"players_img\":[");
        for (size_t j = 0; j < f.players_img.size(); ++j) {
            if (j > 0) out.push_back(',');
            const auto& p = f.players_img[j];
            n = std::snprintf(buf, sizeof(buf), "[%.4f,%.4f,%.4f,%.4f,%.3f,\"%s\"]",
                              p.nx1, p.ny1, p.nx2, p.ny2, p.conf, p.team.c_str());
            out.append(buf, static_cast<size_t>(n));
        }

        out.append("],\"players\":[");
        for (size_t j = 0; j < f.players.size(); ++j) {
            if (j > 0) out.push_back(',');
            const auto& p = f.players[j];
            n = std::snprintf(buf, sizeof(buf), "{\"id\":%d,\"x\":%.2f,\"y\":%.2f,\"team\":\"%s\",\"conf\":%.3f}",
                              p.id, p.x, p.y, p.team.c_str(), p.conf);
            out.append(buf, static_cast<size_t>(n));
        }

        out.append("],\"ball\":null}");
    }
    out.append("]}");
    return out;
}

class MatchAnalysisPipeline {
public:
    std::shared_ptr<PitchPoseDetectorOV> single_pitch;
    std::shared_ptr<EnsemblePitchDetectorOV> ens_pitch;
    std::shared_ptr<PVDetPlayerDetectorOV> player_detector;
    std::string schema;
    std::mutex infer_mu;

    static std::shared_ptr<MatchAnalysisPipeline> make_single(
        const fs::path& pitch_xml, const std::string& device, const fs::path& player_xml) {
        auto p = std::make_shared<MatchAnalysisPipeline>();
        p->single_pitch = std::make_shared<PitchPoseDetectorOV>(pitch_xml, device);
        p->schema = (p->single_pitch->num_kpts == 33) ? "native33" : "legacy39";
        std::error_code ec;
        if (!player_xml.empty() && fs::exists(player_xml, ec)) {
            p->player_detector = PVDetPlayerDetectorOV::get_shared(player_xml, device);
        }
        return p;
    }

    static std::shared_ptr<MatchAnalysisPipeline> make_ensemble(
        const std::vector<std::pair<fs::path, float>>& weighted, const std::string& device, const fs::path& player_xml) {
        auto p = std::make_shared<MatchAnalysisPipeline>();
        p->ens_pitch = std::make_shared<EnsemblePitchDetectorOV>(weighted, device);
        p->schema = (p->ens_pitch->num_kpts == 33) ? "native33" : "legacy39";
        std::error_code ec;
        if (!player_xml.empty() && fs::exists(player_xml, ec)) {
            p->player_detector = PVDetPlayerDetectorOV::get_shared(player_xml, device);
        }
        return p;
    }

    void set_player_detector(const fs::path& player_xml, const std::string& device) {
        std::error_code ec;
        if (player_xml.empty() || !fs::exists(player_xml, ec)) {
            player_detector.reset();
            return;
        }
        fs::path resolved = resolve_fused_xml(player_xml);
        if (player_detector && player_detector->model_xml == resolved) return;
        player_detector = PVDetPlayerDetectorOV::get_shared(resolved, device);
    }

    size_t num_kpts() const {
        return single_pitch ? single_pitch->num_kpts : ens_pitch->num_kpts;
    }

    static ModelStageTimings summarize_stats(const std::vector<std::shared_ptr<InferStats>>& stats_list) {
        double lat_sum = 0.0; size_t lat_cnt = 0; double max_span = 0.0; size_t max_n = 0;
        for (const auto& sp : stats_list) {
            std::lock_guard<std::mutex> lk(sp->mu);
            if (sp->done.empty() || sp->submit.empty()) continue;
            std::unordered_map<size_t, Clock::time_point> sm;
            for (const auto& [k, t] : sp->submit) sm[k] = t;
            bool has_minmax = false;
            Clock::time_point min_s, max_d;
            size_t cnt = 0;
            for (const auto& [k, dt] : sp->done) {
                auto it = sm.find(k);
                if (it == sm.end()) continue;
                lat_sum += std::chrono::duration<double>(dt - it->second).count();
                ++lat_cnt;
                if (!has_minmax) { min_s = it->second; max_d = dt; has_minmax = true; }
                else { min_s = std::min(min_s, it->second); max_d = std::max(max_d, dt); }
                ++cnt;
            }
            if (has_minmax) {
                max_span = std::max(max_span, std::chrono::duration<double>(max_d - min_s).count());
                max_n = std::max(max_n, cnt);
            }
        }
        if (max_n == 0) return {};
        return {
            max_n,
            round_n(1000.0 * (lat_sum / std::max<size_t>(1, lat_cnt)), 1),
            round_n(1000.0 * max_span / static_cast<double>(max_n), 2),
            round_n(static_cast<double>(max_n) / std::max(1e-6, max_span), 1),
            round_n(max_span, 2),
        };
    }

    static std::vector<size_t> detect_scene_cuts(const std::vector<KptMap>& raw, size_t w) {
        size_t n = raw.size();
        std::vector<size_t> cuts = {0};
        double jt = w * 0.055;
        std::vector<double> jumps;
        for (size_t t = 1; t < n; ++t) {
            jumps.clear();
            for (const auto& [kid, kv] : raw[t]) {
                auto it = raw[t - 1].find(kid);
                if (it != raw[t - 1].end()) jumps.push_back(std::hypot(kv.x - it->second.x, kv.y - it->second.y));
            }
            if (jumps.size() >= 2) {
                size_t mid = jumps.size() / 2;
                std::nth_element(jumps.begin(), jumps.begin() + static_cast<ptrdiff_t>(mid), jumps.end());
                if (jumps[mid] > jt) cuts.push_back(t);
            }
        }
        cuts.push_back(n);
        return cuts;
    }

    static std::vector<double> interp_1d(const std::vector<size_t>& ft, const std::vector<size_t>& ts, const std::vector<double>& ys) {
        std::vector<double> out(ft.size());
        size_t j = 0;
        for (size_t i = 0; i < ft.size(); ++i) {
            double t = static_cast<double>(ft[i]);
            if (t <= ts.front()) { out[i] = ys.front(); continue; }
            if (t >= ts.back()) { out[i] = ys.back(); continue; }
            while (j + 1 < ts.size() && ts[j + 1] < t) ++j;
            double a = (t - ts[j]) / std::max(1e-9, static_cast<double>(ts[j + 1] - ts[j]));
            out[i] = ys[j] + a * (ys[j + 1] - ys[j]);
        }
        return out;
    }

    static bool inv3x3_sym(const double a[3][3], double inv[3][3]) {
        double c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
        double c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
        double c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
        double det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
        if (!std::isfinite(det) || std::abs(det) < 1e-12) return false;
        double id = 1.0 / det;
        inv[0][0] = c00 * id;
        inv[0][1] = inv[1][0] = c01 * id;
        inv[0][2] = inv[2][0] = c02 * id;
        inv[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * id;
        inv[1][2] = inv[2][1] = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]) * id;
        inv[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * id;
        return true;
    }

    static std::vector<KptMap> smooth_keypoints_zero_lag(
        const std::vector<KptMap>& raw, const std::vector<size_t>& cuts, size_t n_kpts, size_t w) {
        std::vector<KptMap> out = raw;
        double spike_thr = w * 0.045;

        for (size_t si = 0; si + 1 < cuts.size(); ++si) {
            size_t a = cuts[si], b = cuts[si + 1];
            if (b - a < 4) continue;

            struct Upd { size_t ft; float x, y; };
            std::vector<std::vector<Upd>> per_kid(n_kpts);

            #pragma omp parallel for schedule(dynamic, 4)
            for (int kid = 1; kid <= static_cast<int>(n_kpts); ++kid) {
                std::vector<size_t> ts;
                for (size_t t = a; t < b; ++t) if (raw[t].count(kid)) ts.push_back(t);
                if (ts.size() < 4) continue;

                std::vector<std::vector<size_t>> runs;
                runs.push_back({ts[0]});
                for (size_t i = 1; i < ts.size(); ++i) {
                    size_t tv = ts[i], pt = runs.back().back();
                    const auto& c = raw[tv].at(kid);
                    const auto& p = raw[pt].at(kid);
                    if (tv - pt <= 3 && std::hypot(c.x - p.x, c.y - p.y) <= spike_thr * (tv - pt)) {
                        runs.back().push_back(tv);
                    } else {
                        runs.push_back({tv});
                    }
                }

                auto& upd = per_kid[kid - 1];
                for (const auto& run : runs) {
                    if (run.size() < 4) continue;
                    size_t t0 = run.front(), t1 = run.back();
                    size_t n = t1 - t0 + 1;
                    std::vector<size_t> ft(n);
                    for (size_t i = 0; i < n; ++i) ft[i] = t0 + i;
                    std::vector<double> xr(run.size()), yr(run.size()), wr(run.size());
                    for (size_t i = 0; i < run.size(); ++i) {
                        const auto& kv = raw[run[i]].at(kid);
                        xr[i] = kv.x; yr[i] = kv.y;
                        double cc = std::clamp(static_cast<double>(kv.conf), 0.20, 1.0);
                        wr[i] = cc * cc;
                    }
                    auto ox = interp_1d(ft, run, xr);
                    auto oy = interp_1d(ft, run, yr);
                    auto ow = interp_1d(ft, run, wr);
                    std::vector<uint8_t> pres(n, 0);
                    for (size_t t : run) pres[t - t0] = 1;
                    for (size_t i = 0; i < n; ++i) if (!pres[i]) ow[i] = 0.12;

                    auto solve1d = [&](const std::vector<double>& arr, size_t idx) -> double {
                        size_t lo = idx > 4 ? idx - 4 : 0;
                        size_t hi = std::min(n, idx + 5);
                        size_t m = hi - lo;
                        if (m < 3) return arr[idx];
                        double ww[12];
                        for (size_t k = 0; k < m; ++k) ww[k] = ow[lo + k];
                        double val = arr[idx];
                        for (int pass = 0; pass < 2; ++pass) {
                            double A[3][3]{}, B[3]{};
                            for (size_t k = 0; k < m; ++k) {
                                double tau = static_cast<double>(lo + k) - static_cast<double>(idx);
                                double t2 = tau * tau, wk = ww[k], yk = arr[lo + k];
                                A[0][0] += wk; A[0][1] += wk * tau; A[0][2] += wk * t2;
                                A[1][1] += wk * t2; A[1][2] += wk * t2 * tau;
                                A[2][2] += wk * t2 * t2;
                                B[0] += wk * yk; B[1] += wk * tau * yk; B[2] += wk * t2 * yk;
                            }
                            A[1][0] = A[0][1]; A[2][0] = A[0][2]; A[2][1] = A[1][2];
                            A[0][0] += 1e-6; A[1][1] += 1e-6; A[2][2] += 1e-6;
                            double inv[3][3];
                            if (!inv3x3_sym(A, inv)) break;
                            double b0 = inv[0][0] * B[0] + inv[0][1] * B[1] + inv[0][2] * B[2];
                            double b1 = inv[1][0] * B[0] + inv[1][1] * B[1] + inv[1][2] * B[2];
                            double b2 = inv[2][0] * B[0] + inv[2][1] * B[1] + inv[2][2] * B[2];
                            if (!std::isfinite(b0)) break;
                            val = b0;
                            if (pass == 0) {
                                double res[12], sr[12];
                                for (size_t k = 0; k < m; ++k) {
                                    double tau = static_cast<double>(lo + k) - static_cast<double>(idx);
                                    res[k] = sr[k] = std::abs(arr[lo + k] - (b0 + b1 * tau + b2 * tau * tau));
                                }
                                std::sort(sr, sr + m);
                                double delta = std::max(2.5, 1.8 * sr[m / 2]);
                                for (size_t k = 0; k < m; ++k) {
                                    if (res[k] > delta) ww[k] *= delta / std::max(1e-6, res[k]);
                                }
                            }
                        }
                        return val;
                    };

                    for (size_t i = 0; i < n; ++i) {
                        if (pres[i]) upd.push_back({ft[i], static_cast<float>(solve1d(ox, i)), static_cast<float>(solve1d(oy, i))});
                    }
                }
            }

            for (int kid = 1; kid <= static_cast<int>(n_kpts); ++kid) {
                for (const auto& u : per_kid[kid - 1]) {
                    auto it = out[u.ft].find(kid);
                    if (it != out[u.ft].end()) { it->second.x = u.x; it->second.y = u.y; }
                }
            }
        }
        return out;
    }

    static std::vector<double> savgol_1d(const std::vector<double>& a, size_t win) {
        size_t n = a.size();
        if (n < win) return a;
        std::vector<double> o = a;
        if (win == 7) {
            static constexpr double c[7] = {-2, 3, 6, 7, 6, 3, -2};
            for (size_t i = 3; i + 3 < n; ++i) {
                double s = 0; for (int k = 0; k < 7; ++k) s += c[k] * a[i + k - 3]; o[i] = s / 21.0;
            }
        } else {
            static constexpr double c[5] = {-3, 12, 17, 12, -3};
            for (size_t i = 2; i + 2 < n; ++i) {
                double s = 0; for (int k = 0; k < 5; ++k) s += c[k] * a[i + k - 2]; o[i] = s / 35.0;
            }
        }
        return o;
    }

    static void smooth_homographies_zero_lag(
        const std::vector<bool>& has_raw,
        const std::vector<Mat3>& hp_raw,
        const std::vector<std::vector<std::pair<double, double>>>& inl_pitches,
        const std::vector<size_t>& cuts,
        size_t w, size_t h,
        std::vector<bool>& has_out,
        std::vector<Mat3>& hi_out,
        std::vector<Mat3>& hp_out) {
        size_t n = has_raw.size();
        has_out = has_raw;
        hp_out = hp_raw;
        hi_out.assign(n, Mat3{});
        auto anchors = screen_anchor_pts(w, h);
        std::vector<bool> has_am(n, false);
        std::vector<std::array<std::pair<double, double>, 4>> am(n);

        for (size_t t = 0; t < n; ++t) {
            if (!has_raw[t]) continue;
            Mat3 inv;
            if (!hp_raw[t].inverse(inv)) { has_out[t] = false; continue; }
            hi_out[t] = inv;
            bool ok = true;
            for (int c = 0; c < 4; ++c) {
                double x, y;
                if (project_pt(inv, anchors[c].first, anchors[c].second, x, y) && std::abs(x) <= 250.0 && std::abs(y) <= 250.0) {
                    am[t][c] = {x, y};
                } else { ok = false; break; }
            }
            has_am[t] = ok;
        }

        for (size_t si = 0; si + 1 < cuts.size(); ++si) {
            size_t a = cuts[si], b = cuts[si + 1];
            std::vector<size_t> vts;
            for (size_t t = a; t < b; ++t) if (has_am[t]) vts.push_back(t);
            if (vts.size() < 5) continue;

            std::vector<std::vector<size_t>> runs = {{vts[0]}};
            for (size_t i = 1; i < vts.size(); ++i) {
                size_t tv = vts[i], pt = runs.back().back();
                double jm = 0;
                for (int c = 0; c < 4; ++c) jm += std::hypot(am[tv][c].first - am[pt][c].first, am[tv][c].second - am[pt][c].second);
                jm *= 0.25;
                if (tv - pt <= 3 && jm <= 5.0 * (tv - pt)) runs.back().push_back(tv);
                else runs.push_back({tv});
            }

            for (const auto& run : runs) {
                if (run.size() < 5) continue;
                size_t t0 = run.front(), t1 = run.back(), rn = t1 - t0 + 1;
                std::vector<size_t> ft(rn);
                for (size_t i = 0; i < rn; ++i) ft[i] = t0 + i;
                size_t win = rn >= 7 ? 7 : 5;
                std::vector<double> sx[4], sy[4];
                for (int c = 0; c < 4; ++c) {
                    std::vector<double> xs(run.size()), ys(run.size());
                    for (size_t i = 0; i < run.size(); ++i) { xs[i] = am[run[i]][c].first; ys[i] = am[run[i]][c].second; }
                    sx[c] = savgol_1d(interp_1d(ft, run, xs), win);
                    sy[c] = savgol_1d(interp_1d(ft, run, ys), win);
                }
                for (size_t i = 0; i < rn; ++i) {
                    size_t t = ft[i];
                    if (!has_out[t]) continue;
                    std::pair<double, double> dst[4] = {{sx[0][i], sy[0][i]}, {sx[1][i], sy[1][i]}, {sx[2][i], sy[2][i]}, {sx[3][i], sy[3][i]}};
                    Mat3 his, hps;
                    if (solve_homography_4pt(anchors.data(), dst, his) && his.inverse(hps)) {
                        const auto& ref = inl_pitches[t].empty() ? std::vector<std::pair<double, double>>{{52.5, 34.0}} : inl_pitches[t];
                        if (PitchHomography2D::is_valid_homography(hps, ref)) {
                            hp_out[t] = hps;
                            hi_out[t] = his;
                        }
                    }
                }
            }
        }
    }

    static std::vector<TaggedBox> warp_boxes(
        const std::vector<TaggedBox>& boxes, const Mat3* h_src_i2p, const Mat3* h_dst_p2i, size_t w, size_t h) {
        if (!h_src_i2p || !h_dst_p2i || boxes.empty()) return boxes;
        Mat3 hw = (*h_dst_p2i) * (*h_src_i2p);
        double wf = static_cast<double>(w), hf = static_cast<double>(h);
        auto out = boxes;
        for (auto& tb : out) {
            double fx = 0.5 * (tb.b[0] + tb.b[2]) * wf;
            double fy = tb.b[3] * hf;
            double px, py;
            if (project_pt(hw, fx, fy, px, py)) {
                double dx = px / wf - 0.5 * (tb.b[0] + tb.b[2]);
                double dy = py / hf - tb.b[3];
                if (std::isfinite(dx) && std::isfinite(dy) && std::hypot(dx, dy) <= 0.16) {
                    tb.b[0] = std::clamp(tb.b[0] + dx, 0.0, 1.0);
                    tb.b[2] = std::clamp(tb.b[2] + dx, 0.0, 1.0);
                    tb.b[1] = std::clamp(tb.b[1] + dy, 0.0, 1.0);
                    tb.b[3] = std::clamp(tb.b[3] + dy, 0.0, 1.0);
                }
            }
        }
        return out;
    }

    static std::vector<TaggedBox> match_and_interp(
        const std::vector<TaggedBox>& ba, const std::vector<TaggedBox>& bb, double alpha,
        const Mat3* hi_a, const Mat3* hi_b, const Mat3* hp_t, size_t w, size_t h) {
        if (ba.empty() && bb.empty()) return {};
        if (ba.empty()) return alpha > 0.6 ? bb : std::vector<TaggedBox>{};
        if (bb.empty()) return alpha < 0.4 ? ba : std::vector<TaggedBox>{};
        auto a = warp_boxes(ba, hi_a, hp_t, w, h);
        auto b = warp_boxes(bb, hi_b, hp_t, w, h);

        struct Pair { double sc; size_t ia, ib; };
        std::vector<Pair> pairs;
        pairs.reserve(a.size() * b.size());
        for (size_t ia = 0; ia < a.size(); ++ia) {
            double cax = 0.5 * (a[ia].b[0] + a[ia].b[2]), cay = 0.5 * (a[ia].b[1] + a[ia].b[3]);
            double aa = std::max(0.0, a[ia].b[2] - a[ia].b[0]) * std::max(0.0, a[ia].b[3] - a[ia].b[1]);
            for (size_t ib = 0; ib < b.size(); ++ib) {
                double cbx = 0.5 * (b[ib].b[0] + b[ib].b[2]), cby = 0.5 * (b[ib].b[1] + b[ib].b[3]);
                double dist = std::hypot(cax - cbx, cay - cby);
                double xx1 = std::max(a[ia].b[0], b[ib].b[0]), yy1 = std::max(a[ia].b[1], b[ib].b[1]);
                double xx2 = std::min(a[ia].b[2], b[ib].b[2]), yy2 = std::min(a[ia].b[3], b[ib].b[3]);
                double inter = std::max(0.0, xx2 - xx1) * std::max(0.0, yy2 - yy1);
                double ab = std::max(0.0, b[ib].b[2] - b[ib].b[0]) * std::max(0.0, b[ib].b[3] - b[ib].b[1]);
                double iou = inter / (aa + ab - inter + 1e-7);
                if (iou < 0.18 && dist > 0.085 * 0.65) continue;
                pairs.push_back({iou + std::clamp(1.0 - dist / 0.085, 0.0, 1.0) * 0.35, ia, ib});
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) { return x.sc > y.sc; });
        std::vector<uint8_t> ua(a.size(), 0), ub(b.size(), 0);
        std::vector<TaggedBox> out;
        for (const auto& p : pairs) {
            if (ua[p.ia] || ub[p.ib]) continue;
            ua[p.ia] = ub[p.ib] = 1;
            const auto& A = a[p.ia].b; const auto& B = b[p.ib].b;
            out.push_back({{
                round_n((1.0 - alpha) * A[0] + alpha * B[0], 4),
                round_n((1.0 - alpha) * A[1] + alpha * B[1], 4),
                round_n((1.0 - alpha) * A[2] + alpha * B[2], 4),
                round_n((1.0 - alpha) * A[3] + alpha * B[3], 4),
                round_n((1.0 - alpha) * A[4] + alpha * B[4], 3),
            }, alpha <= 0.5 ? a[p.ia].team : b[p.ib].team});
        }
        if (alpha <= 0.5) {
            for (size_t i = 0; i < a.size(); ++i) if (!ua[i] && a[i].b[4] >= 0.48) out.push_back(a[i]);
        } else {
            for (size_t i = 0; i < b.size(); ++i) if (!ub[i] && b[i].b[4] >= 0.48) out.push_back(b[i]);
        }
        return out;
    }

    static std::vector<std::vector<TaggedBox>> build_full_players(
        const std::unordered_map<size_t, std::vector<TaggedBox>>& kf,
        size_t n_frames, const std::vector<size_t>& cuts,
        const std::vector<bool>& has_h, const std::vector<Mat3>& hi, const std::vector<Mat3>& hp, size_t w, size_t h) {
        std::vector<std::vector<TaggedBox>> full(n_frames);
        for (const auto& [k, v] : kf) if (k < n_frames) full[k] = v;
        for (size_t si = 0; si + 1 < cuts.size(); ++si) {
            size_t a = cuts[si], b = cuts[si + 1];
            std::vector<size_t> kfs;
            for (size_t t = a; t < b; ++t) if (kf.count(t)) kfs.push_back(t);
            if (kfs.empty()) continue;
            size_t first = kfs.front();
            for (size_t t = a; t < first; ++t) {
                if (first - t <= 3) full[t] = warp_boxes(kf.at(first), has_h[first] ? &hi[first] : nullptr, has_h[t] ? &hp[t] : nullptr, w, h);
            }
            for (size_t j = 0; j + 1 < kfs.size(); ++j) {
                size_t k0 = kfs[j], k1 = kfs[j + 1];
                if (k1 - k0 <= 1) continue;
                double span = static_cast<double>(k1 - k0);
                for (size_t t = k0 + 1; t < k1; ++t) {
                    full[t] = match_and_interp(kf.at(k0), kf.at(k1), (t - k0) / span,
                                               has_h[k0] ? &hi[k0] : nullptr, has_h[k1] ? &hi[k1] : nullptr,
                                               has_h[t] ? &hp[t] : nullptr, w, h);
                }
            }
            size_t last = kfs.back();
            for (size_t t = last + 1; t < b; ++t) {
                if (t - last <= 3) full[t] = warp_boxes(kf.at(last), has_h[last] ? &hi[last] : nullptr, has_h[t] ? &hp[t] : nullptr, w, h);
            }
        }
        return full;
    }

    struct GrayDiskStore {
        fs::path tmp_path;
        std::FILE* fp = nullptr;
        size_t frame_bytes = 0;
        size_t count = 0;

        GrayDiskStore(const fs::path& dir, size_t fb) : frame_bytes(fb) {
            tmp_path = dir / ".pv_gray_tmp.bin";
            fp = _wfopen(tmp_path.wstring().c_str(), L"w+b");
        }
        ~GrayDiskStore() { close_and_remove(); }
        GrayDiskStore(const GrayDiskStore&) = delete;
        GrayDiskStore& operator=(const GrayDiskStore&) = delete;

        void push(const std::vector<uint8_t>& g) {
            if (fp && g.size() == frame_bytes) {
                std::fwrite(g.data(), 1, frame_bytes, fp);
                ++count;
            }
        }
        void finish_writes() {
            if (fp) std::fflush(fp);
        }
        bool read_pair(size_t i_prev, size_t i_curr, std::vector<uint8_t>& g_prev, std::vector<uint8_t>& g_curr) const {
            if (!fp || i_curr >= count || i_prev >= count) return false;
            g_prev.resize(frame_bytes);
            g_curr.resize(frame_bytes);
            if (_fseeki64(fp, static_cast<int64_t>(i_prev) * static_cast<int64_t>(frame_bytes), SEEK_SET) != 0) return false;
            if (std::fread(g_prev.data(), 1, frame_bytes, fp) != frame_bytes) return false;
            if (i_curr != i_prev + 1) {
                if (_fseeki64(fp, static_cast<int64_t>(i_curr) * static_cast<int64_t>(frame_bytes), SEEK_SET) != 0) return false;
            }
            return std::fread(g_curr.data(), 1, frame_bytes, fp) == frame_bytes;
        }
        void close_and_remove() {
            if (fp) {
                std::fclose(fp);
                fp = nullptr;
            }
            if (!tmp_path.empty()) {
                std::error_code ec;
                fs::remove(tmp_path, ec);
                tmp_path.clear();
            }
        }
    };

    AnalysisResult analyze_video(const fs::path& video_path, const fs::path& out_json_path,
                                 const std::string& kp_mode_in = "balanced", ProgressTracker* prog = nullptr) {
        auto t0 = Clock::now();
        auto hdr = probe_video_header(video_path);
        size_t w = hdr.w, h = hdr.h;
        double fps = hdr.fps;
        bool has_pv = static_cast<bool>(player_detector);
        size_t pv_stride = fps <= 38.0 ? 2 : 3;
        size_t max_w = has_pv ? player_detector->img_w : 640;
        size_t max_h = has_pv ? player_detector->img_h : 360;

        std::string kp_mode = to_lower_ascii(kp_mode_in);
        if (kp_mode != "precision" && kp_mode != "turbo") kp_mode = "balanced";
        size_t kp_stride = (kp_mode == "precision") ? 1 : 2;
        bool kp_adaptive = (kp_mode == "balanced");

        if (prog) prog->update_stage("inference", 0, hdr.total, 1.0);

        std::lock_guard<std::mutex> lock(infer_mu);
        auto t_s1 = Clock::now();
        auto err_mu = std::make_shared<std::mutex>();
        auto err_msg = std::make_shared<std::string>();

        struct PitchSink {
            size_t dw, dh;
            std::shared_ptr<BoundedQueue<QueueItem>> q;
            std::shared_ptr<std::mutex> mu;
            std::shared_ptr<std::unordered_map<size_t, KptMap>> out;
            std::shared_ptr<InferStats> stats;
        };
        std::vector<PitchSink> pitch_sinks;
        std::vector<std::thread> workers;

        auto add_pitch = [&](const std::shared_ptr<PitchPoseDetectorOV>& det, size_t qcap) {
            PitchSink ps{
                det->img_w, det->img_h,
                std::make_shared<BoundedQueue<QueueItem>>(qcap),
                std::make_shared<std::mutex>(),
                std::make_shared<std::unordered_map<size_t, KptMap>>(),
                std::make_shared<InferStats>()
            };
            auto ws = det->spawn_consumers(ps.q, ps.mu, ps.out, w, h, ps.stats, err_mu, err_msg);
            for (auto& th : ws) workers.push_back(std::move(th));
            pitch_sinks.push_back(std::move(ps));
        };

        if (single_pitch) add_pitch(single_pitch, 24);
        else for (const auto& d : ens_pitch->detectors) add_pitch(d, 20);

        auto pv_q = std::make_shared<BoundedQueue<QueueItem>>(16);
        auto pv_mu = std::make_shared<std::mutex>();
        auto pv_out = std::make_shared<std::unordered_map<size_t, std::vector<RawBox>>>();
        auto pv_labs = std::make_shared<std::unordered_map<size_t, std::vector<LabFeat>>>();
        auto pv_stats = std::make_shared<InferStats>();
        if (has_pv) {
            auto ws = player_detector->spawn_consumers(pv_q, pv_mu, pv_out, pv_labs, pv_stats, err_mu, err_msg);
            for (auto& th : ws) workers.push_back(std::move(th));
        }

        FfmpegFrameStream stream(video_path, hdr, max_w, max_h);
        size_t fw = stream.out_w, fh = stream.out_h;
        size_t g_step = std::max<size_t>(1, fw / 320);
        size_t gw = (fw + g_step - 1) / g_step;
        size_t gh = (fh + g_step - 1) / g_step;
        double flow_sx = static_cast<double>(gw) / static_cast<double>(w);
        double flow_sy = static_cast<double>(gh) / static_cast<double>(h);

        GrayDiskStore gray_store(AppPaths::instance().outputs_dir, gw * gh);
        std::vector<uint8_t> prev_gray, cur_gray(gw * gh);
        std::vector<double> pts_list;
        std::vector<uint8_t> kp_is_kf;
        std::vector<uint8_t> hard_cut_flags;
        size_t n_frames = 0;
        ptrdiff_t last_kp_idx = -999, last_pv_idx = -999, last_idx = -1;
        bool prev_hard_cut = false;
        std::vector<uint8_t> last_frame, frame_buf;
        double decode_acc = 0.0;

        auto push_pitch_frame = [&](size_t fidx, const std::vector<uint8_t>& fb) {
            std::vector<std::pair<std::pair<size_t, size_t>, std::vector<uint8_t>>> rcache;
            for (auto& ps : pitch_sinks) {
                const std::vector<uint8_t>* found_buf = nullptr;
                for (const auto& [dim, b] : rcache) {
                    if (dim.first == ps.dw && dim.second == ps.dh) { found_buf = &b; break; }
                }
                if (!found_buf) {
                    rcache.push_back({{ps.dw, ps.dh}, resize_bgr_bilinear(fb.data(), fw, fh, ps.dw, ps.dh)});
                    found_buf = &rcache.back().second;
                }
                ps.q->push({fidx, *found_buf});
            }
        };

        size_t idx = 0;
        double t_sec = 0.0;
        while (true) {
            auto td0 = Clock::now();
            bool ok = stream.next_frame(idx, t_sec, frame_buf);
            decode_acc += std::chrono::duration<double>(Clock::now() - td0).count();
            if (!ok) break;
            pts_list.push_back(t_sec);

            size_t gi = 0;
            for (size_t y = 0; y < fh; y += g_step) {
                size_t ro = y * fw * 3;
                for (size_t x = 0; x < fw; x += g_step) cur_gray[gi++] = frame_buf[ro + x * 3 + 1];
            }
            double motion_diff = 0.0;
            bool hard_cut = false;
            if (!prev_gray.empty()) {
                uint64_t sa = 0, cnt = 0;
                for (size_t y = 0; y < gh; y += 2) {
                    size_t ro = y * gw;
                    for (size_t x = 0; x < gw; x += 2) {
                        sa += static_cast<uint64_t>(std::abs(static_cast<int>(cur_gray[ro + x]) - static_cast<int>(prev_gray[ro + x])));
                        ++cnt;
                    }
                }
                if (cnt > 0) {
                    motion_diff = static_cast<double>(sa) / cnt;
                    if (motion_diff > 22.0) hard_cut = true;
                }
            }
            gray_store.push(cur_gray);
            prev_gray.swap(cur_gray);
            if (cur_gray.size() != gw * gh) cur_gray.resize(gw * gh);
            hard_cut_flags.push_back(hard_cut ? 1 : 0);

            bool fast_pan = kp_adaptive && (motion_diff > 5.5);
            bool run_kp = (kp_stride <= 1 || idx == 0 || fast_pan || hard_cut || prev_hard_cut ||
                           (static_cast<ptrdiff_t>(idx) - last_kp_idx) >= static_cast<ptrdiff_t>(kp_stride));
            kp_is_kf.push_back(run_kp ? 1 : 0);
            if (run_kp) {
                push_pitch_frame(idx, frame_buf);
                last_kp_idx = static_cast<ptrdiff_t>(idx);
            }

            bool run_pv = has_pv && (idx == 0 || (static_cast<ptrdiff_t>(idx) - last_pv_idx) >= static_cast<ptrdiff_t>(pv_stride) || hard_cut);
            if (run_pv) {
                pv_q->push({idx, resize_bgr_bilinear(frame_buf.data(), fw, fh, player_detector->img_w, player_detector->img_h)});
                last_pv_idx = static_cast<ptrdiff_t>(idx);
            }
            if (!run_kp || (has_pv && !run_pv)) {
                last_idx = static_cast<ptrdiff_t>(idx);
                last_frame = frame_buf;
            }
            prev_hard_cut = hard_cut;
            ++n_frames;
            if (prog && (n_frames % 15 == 0)) {
                prog->update_stage("inference", n_frames, hdr.total > 0 ? hdr.total : n_frames);
            }
        }

        if (n_frames > 1 && last_idx == static_cast<ptrdiff_t>(n_frames - 1) && !last_frame.empty()) {
            size_t li = static_cast<size_t>(last_idx);
            if (last_kp_idx != static_cast<ptrdiff_t>(li)) {
                push_pitch_frame(li, last_frame);
                kp_is_kf[li] = 1;
            }
            if (has_pv && last_pv_idx != static_cast<ptrdiff_t>(li)) {
                pv_q->push({li, resize_bgr_bilinear(last_frame.data(), fw, fh, player_detector->img_w, player_detector->img_h)});
            }
        }

        gray_store.finish_writes();
        for (auto& ps : pitch_sinks) ps.q->close();
        if (has_pv) pv_q->close();
        for (auto& th : workers) th.join();

        if (!err_msg->empty()) throw std::runtime_error("Inference worker failed: " + *err_msg);
        double stage1_sec = std::chrono::duration<double>(Clock::now() - t_s1).count();
        if (prog) prog->update_stage("post", n_frames, n_frames, 91.0);

        std::vector<KptMap> raw_seq;
        if (single_pitch) {
            raw_seq.resize(n_frames);
            const auto& m = *pitch_sinks[0].out;
            for (size_t i = 0; i < n_frames; ++i) {
                auto it = m.find(i);
                if (it != m.end()) raw_seq[i] = it->second;
            }
        } else {
            std::vector<std::shared_ptr<std::unordered_map<size_t, KptMap>>> outs;
            for (const auto& ps : pitch_sinks) outs.push_back(ps.out);
            raw_seq = ens_pitch->fuse_all_frames(outs, n_frames, w, h);
        }

        // Interpolate skipped keypoint frames strictly within the same shot (no cross-cut blending)
        if (n_frames >= 2) {
            std::vector<ptrdiff_t> prev_kf(n_frames, -1), next_kf(n_frames, -1);
            ptrdiff_t cur = -1;
            for (size_t i = 0; i < n_frames; ++i) {
                if (hard_cut_flags[i]) cur = -1;
                if (kp_is_kf[i]) cur = static_cast<ptrdiff_t>(i);
                prev_kf[i] = cur;
            }
            cur = -1;
            for (size_t ri = n_frames; ri-- > 0;) {
                if (kp_is_kf[ri]) cur = static_cast<ptrdiff_t>(ri);
                next_kf[ri] = cur;
                if (hard_cut_flags[ri]) cur = -1;
            }
            const float max_jump_per_f = static_cast<float>(w) * 0.06f;
            for (size_t i = 0; i < n_frames; ++i) {
                if (kp_is_kf[i]) continue;
                ptrdiff_t a = prev_kf[i], b = next_kf[i];
                if (a >= 0 && b >= 0 && a != b) {
                    float span = static_cast<float>(b - a);
                    float alpha = static_cast<float>(static_cast<ptrdiff_t>(i) - a) / span;
                    const auto& ma = raw_seq[static_cast<size_t>(a)];
                    const auto& mb = raw_seq[static_cast<size_t>(b)];
                    KptMap interp;
                    interp.reserve(std::max(ma.size(), mb.size()));
                    for (const auto& [kid, ka] : ma) {
                        auto itb = mb.find(kid);
                        if (itb != mb.end()) {
                            const auto& kb = itb->second;
                            if (std::hypot(kb.x - ka.x, kb.y - ka.y) <= max_jump_per_f * span) {
                                interp[kid] = {
                                    ka.x + alpha * (kb.x - ka.x),
                                    ka.y + alpha * (kb.y - ka.y),
                                    std::min(ka.conf, kb.conf) * 0.98f
                                };
                            } else {
                                interp[kid] = (alpha <= 0.5f) ? ka : kb;
                            }
                        } else if (alpha <= 0.5f) {
                            interp[kid] = ka;
                        }
                    }
                    if (alpha > 0.5f) {
                        for (const auto& [kid, kb] : mb) {
                            if (!interp.count(kid)) interp[kid] = kb;
                        }
                    }
                    raw_seq[i] = std::move(interp);
                } else if (a >= 0) {
                    raw_seq[i] = raw_seq[static_cast<size_t>(a)];
                } else if (b >= 0) {
                    raw_seq[i] = raw_seq[static_cast<size_t>(b)];
                }
            }
        }

        auto cuts = detect_scene_cuts(raw_seq, w);
        std::unordered_map<size_t, std::vector<TaggedBox>> kf_tagged;
        if (!pv_out->empty() && !pv_labs->empty()) {
            auto kf_teams = classify_keyframe_teams_from_labs(*pv_out, *pv_labs, cuts, n_frames);
            for (const auto& [fi, boxes] : *pv_out) {
                auto tit = kf_teams.find(fi);
                auto& dst = kf_tagged[fi];
                dst.reserve(boxes.size());
                for (size_t bi = 0; bi < boxes.size(); ++bi) {
                    const char* tm = (tit != kf_teams.end() && bi < tit->second.size()) ? tit->second[bi] : "P";
                    dst.push_back({boxes[bi], tm});
                }
            }
        }
        pv_labs->clear();

        auto kpts_seq = smooth_keypoints_zero_lag(raw_seq, cuts, num_kpts(), w);

        PitchHomography2D hom(schema);
        std::vector<bool> has_hp_raw(n_frames, false);
        std::vector<Mat3> hp_raw(n_frames);
        std::vector<HomographyInfo> h_infos(n_frames);
        std::vector<std::vector<std::pair<double, double>>> inl_pitches(n_frames);
        std::unordered_set<size_t> cut_set(cuts.begin(), cuts.end());

        std::vector<uint8_t> gp_buf, gc_buf;
        for (size_t i = 0; i < n_frames; ++i) {
            if (i > 0 && cut_set.count(i)) hom.reset();
            size_t n_cand = 0;
            for (const auto& [kid, kv] : kpts_seq[i]) if (kv.conf >= hom.fallback_conf) ++n_cand;
            Mat3 hf;
            bool has_hf = false;
            bool flow_tried = false;
            if (n_cand < 4 && hom.has_h && hom.hold_count < 6 && i > 0) {
                flow_tried = true;
                if (gray_store.read_pair(i - 1, i, gp_buf, gc_buf)) {
                    has_hf = estimate_camera_flow_homography(gp_buf.data(), gc_buf.data(), gw, gh, flow_sx, flow_sy, hf);
                }
            }
            auto hi = hom.update(kpts_seq[i], w, h, has_hf ? &hf : nullptr);
            if (std::string_view(hi.status) == "HOLD" && !flow_tried && hom.hold_count <= 6 && i > 0) {
                if (gray_store.read_pair(i - 1, i, gp_buf, gc_buf) &&
                    estimate_camera_flow_homography(gp_buf.data(), gc_buf.data(), gw, gh, flow_sx, flow_sy, hf)) {
                    if (hom.hold_count > 0) --hom.hold_count;
                    hi = hom.update({}, w, h, &hf);
                }
            }
            has_hp_raw[i] = hom.has_h;
            hp_raw[i] = hom.h_p2i;
            inl_pitches[i] = hi.inlier_pitch;
            h_infos[i] = std::move(hi);
        }
        gray_store.close_and_remove();
        if (prog) prog->update_stage("post", n_frames, n_frames, 95.0);

        std::vector<bool> has_h_sm;
        std::vector<Mat3> hi_sm, hp_sm;
        smooth_homographies_zero_lag(has_hp_raw, hp_raw, inl_pitches, cuts, w, h, has_h_sm, hi_sm, hp_sm);

        std::vector<std::vector<TaggedBox>> full_players;
        if (has_pv) full_players = build_full_players(kf_tagged, n_frames, cuts, has_h_sm, hi_sm, hp_sm, w, h);

        // Parallel Stage 5 projection (wireframe, FOV, kpts_img, kpts_2d)
        const double px_scale = static_cast<double>(std::max(w, h)) / 1920.0;
        const double polish_max = 18.0 * px_scale;
        const double inlier_thr = 30.0 * px_scale;
        const double nms_dist = std::max(16.0, w * 0.014);
        const double inv_w = 1.0 / static_cast<double>(w);
        const double inv_h = 1.0 / static_cast<double>(h);
        const auto& wf_pls = fifa_wireframe_polylines();

        std::vector<FrameEntry> timeline(n_frames);

        #pragma omp parallel for schedule(static)
        for (int64_t ii = 0; ii < static_cast<int64_t>(n_frames); ++ii) {
            size_t i = static_cast<size_t>(ii);
            auto& fe = timeline[i];
            fe.frame = i + 1;
            fe.t = round_n(i < pts_list.size() ? pts_list[i] : (i / fps), 4);
            fe.radar_status = h_infos[i].status;
            fe.inliers = h_infos[i].inliers;
            fe.reproj_px = round_n(h_infos[i].reproj_px, 2);

            KptMap kpts = kpts_seq[i];
            const Mat3* hp = has_h_sm[i] ? &hp_sm[i] : nullptr;
            const Mat3* hi = has_h_sm[i] ? &hi_sm[i] : nullptr;

            if (hp && fe.radar_status == "OK" && fe.inliers >= 6 && h_infos[i].reproj_px <= 6.0) {
                for (auto& [kid, kv] : kpts) {
                    if (kv.conf < 0.62f) {
                        auto cit = hom.coords_map->find(kid);
                        if (cit != hom.coords_map->end()) {
                            double prx, pry;
                            if (project_pt(*hp, cit->second.first, cit->second.second, prx, pry)) {
                                double err = std::hypot(prx - kv.x, pry - kv.y);
                                if (err >= 2.0 && err <= polish_max) {
                                    double alpha = std::min(0.35, 0.35 * ((0.65 - kv.conf) / 0.30));
                                    kv.x = static_cast<float>((1.0 - alpha) * kv.x + alpha * prx);
                                    kv.y = static_cast<float>((1.0 - alpha) * kv.y + alpha * pry);
                                }
                            }
                        }
                    }
                }
            }

            // Dedupe + classify keypoints
            struct SK { int ok; double neg_err, conf; int id; double x, y; };
            std::vector<SK> scored;
            scored.reserve(kpts.size());
            for (const auto& [kid, kv] : kpts) {
                double err = 999.0; int is_ok = 1;
                if (hp) {
                    auto cit = hom.coords_map->find(kid);
                    if (cit != hom.coords_map->end()) {
                        double prx, pry;
                        if (project_pt(*hp, cit->second.first, cit->second.second, prx, pry)) {
                            err = std::hypot(prx - kv.x, pry - kv.y);
                            is_ok = (err <= inlier_thr) ? 1 : 0;
                        }
                    }
                }
                scored.push_back({is_ok, -std::min(err, 200.0), kv.conf, kid, kv.x, kv.y});
            }
            std::sort(scored.begin(), scored.end(), [](const SK& a, const SK& b) {
                if (a.ok != b.ok) return a.ok > b.ok;
                if (a.neg_err != b.neg_err) return a.neg_err > b.neg_err;
                return a.conf > b.conf;
            });
            for (const auto& sk : scored) {
                bool dup = false;
                for (const auto& k : fe.kpts_img) {
                    if (std::hypot(sk.x - k.nx * w, sk.y - k.ny * h) < nms_dist) { dup = true; break; }
                }
                if (!dup) fe.kpts_img.push_back({sk.id, round_n(sk.x * inv_w, 4), round_n(sk.y * inv_h, 4), round_n(sk.conf, 2), sk.ok});
            }

            if (hi && hp) {
                // FOV convex hull
                std::vector<std::array<double, 2>> pts_m;
                for (const auto& [xm, ym] : hom.pitch_grid) {
                    double z = hp->m[6] * xm + hp->m[7] * ym + hp->m[8];
                    if (z > 1e-4) {
                        double u = (hp->m[0] * xm + hp->m[1] * ym + hp->m[2]) / z;
                        double v = (hp->m[3] * xm + hp->m[4] * ym + hp->m[5]) / z;
                        if (u >= 0.0 && u <= w && v >= 0.0 && v <= h) pts_m.push_back({xm, ym});
                    }
                }
                if (pts_m.size() >= 3) {
                    auto hull = convex_hull_2d(std::move(pts_m));
                    fe.fov.reserve(hull.size());
                    for (const auto& pt : hull) fe.fov.push_back({round_n(pt[0], 2), round_n(pt[1], 2)});
                }

                // Wireframe projection
                for (const auto& pl : wf_pls) {
                    std::vector<std::array<double, 2>> pts;
                    pts.reserve(pl.size());
                    bool any_vis = false;
                    for (const auto& [xm, ym] : pl) {
                        double z = hp->m[6] * xm + hp->m[7] * ym + hp->m[8];
                        if (z > 1e-3) {
                            double nx = (hp->m[0] * xm + hp->m[1] * ym + hp->m[2]) / z * inv_w;
                            double ny = (hp->m[3] * xm + hp->m[4] * ym + hp->m[5]) / z * inv_h;
                            if (nx >= -0.15 && nx <= 1.15 && ny >= -0.15 && ny <= 1.15) any_vis = true;
                            pts.push_back({round_n(nx, 4), round_n(ny, 4)});
                        }
                    }
                    if (any_vis && pts.size() >= 2) fe.wireframe.push_back(std::move(pts));
                }

                // 2D keypoints
                for (const auto& k : fe.kpts_img) {
                    if (k.ok != 1) continue;
                    double xm, ym;
                    if (project_pt(*hi, k.nx * w, k.ny * h, xm, ym) && xm >= -2.0 && xm <= PITCH_L + 2.0 && ym >= -2.0 && ym <= PITCH_W + 2.0) {
                        fe.kpts_2d.push_back({round_n(xm, 2), round_n(ym, 2), k.conf});
                    }
                }
            }
        }

        // Sequential persistent 2D pitch track IDs (team-aware to prevent cross-team ID swaps)
        if (has_pv) {
            struct Trk { double x, y; size_t lf; std::string team; };
            std::unordered_map<int, Trk> active;
            int next_id = 1;
            for (size_t i = 0; i < n_frames; ++i) {
                if (cut_set.count(i)) active.clear();
                auto& fe = timeline[i];
                const auto& raw_p = full_players[i];
                if (raw_p.empty()) continue;
                if (has_h_sm[i]) {
                    const Mat3& hi = hi_sm[i];
                    for (auto it = active.begin(); it != active.end();) {
                        if (i - it->second.lf > 8) it = active.erase(it);
                        else ++it;
                    }
                    std::unordered_set<int> used;
                    for (const auto& tb : raw_p) {
                        double fx = 0.5 * (tb.b[0] + tb.b[2]) * w, fy = tb.b[3] * h;
                        double xm, ym;
                        if (!project_pt(hi, fx, fy, xm, ym) || xm < -2.5 || xm > PITCH_L + 2.5 || ym < -2.5 || ym > PITCH_W + 2.5) continue;
                        double cx = round_n(std::clamp(xm, 0.0, static_cast<double>(PITCH_L)), 2);
                        double cy = round_n(std::clamp(ym, 0.0, static_cast<double>(PITCH_W)), 2);
                        fe.players_img.push_back({tb.b[0], tb.b[1], tb.b[2], tb.b[3], tb.b[4], tb.team});
                        int best_tid = -1; double best_cost = 2.2;
                        for (const auto& [tid, tr] : active) {
                            if (used.count(tid)) continue;
                            double dm = std::hypot(cx - tr.x, cy - tr.y);
                            if (dm > 2.2) continue;
                            std::string_view tsv(tb.team ? tb.team : "P");
                            double pen = (tsv != "P" && tr.team != "P" && tsv != tr.team) ? 1.5 : 0.0;
                            if (dm + pen < best_cost) { best_cost = dm + pen; best_tid = tid; }
                        }
                        if (best_tid < 0) best_tid = next_id++;
                        used.insert(best_tid);
                        std::string_view tsv_cur(tb.team ? tb.team : "P");
                        std::string next_tm = (tsv_cur != "P") ? std::string(tsv_cur) : (active.count(best_tid) ? active[best_tid].team : std::string("P"));
                        active[best_tid] = {cx, cy, i, std::move(next_tm)};
                        fe.players.push_back({best_tid, cx, cy, tb.team, tb.b[4]});
                    }
                } else {
                    for (const auto& tb : raw_p) fe.players_img.push_back({tb.b[0], tb.b[1], tb.b[2], tb.b[3], tb.b[4], tb.team});
                }
            }
        }

        smooth_teams_by_track(timeline);

        double elapsed = round_n(std::chrono::duration<double>(Clock::now() - t0).count(), 2);
        double post_sec = round_n(std::max(0.0, elapsed - stage1_sec), 2);
        std::vector<std::shared_ptr<InferStats>> pstats;
        for (const auto& ps : pitch_sinks) pstats.push_back(ps.stats);

        AnalysisResult res;
        res.video = path_to_utf8(video_path.filename());
        res.schema = schema;
        res.has_player_model = has_pv;
        if (has_pv) res.player_model = path_to_utf8(player_detector->model_xml.filename());
        res.width = w; res.height = h; res.fps = fps;
        res.total_frames = n_frames;
        res.elapsed_sec = elapsed;
        res.avg_fps = round_n(static_cast<double>(n_frames) / std::max(1e-3, elapsed), 1);
        res.timings = {
            round_n(stage1_sec, 2),
            {round_n(decode_acc, 2), round_n(1000.0 * decode_acc / std::max<size_t>(1, n_frames), 2),
             round_n(static_cast<double>(n_frames) / std::max(1e-6, decode_acc), 1)},
            summarize_stats(pstats),
            has_pv ? summarize_stats({pv_stats}) : ModelStageTimings{},
            post_sec,
            round_n(1000.0 * post_sec / std::max<size_t>(1, n_frames), 2),
            elapsed,
            round_n(1000.0 * elapsed / std::max<size_t>(1, n_frames), 2),
        };
        res.timeline = std::move(timeline);

        if (prog) prog->update_stage("writing", n_frames, n_frames, 98.0);
        std::string payload = serialize_analysis_result_fast(res);
        std::ofstream ofs(out_json_path, std::ios::binary);
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        return res;
    }
};

} // namespace pv
