#pragma once

#include "types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace pv {

struct KfFrame {
    size_t w = 0;
    size_t h = 0;
    std::vector<uint8_t> bgr;
};

inline const std::array<float, 256>& srgb_to_lin_lut() {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> a{};
        for (int i = 0; i < 256; ++i) {
            float v = static_cast<float>(i) / 255.0f;
            a[i] = (v > 0.04045f) ? std::pow((v + 0.055f) / 1.055f, 2.4f) : (v / 12.92f);
        }
        return a;
    }();
    return lut;
}

inline void bgr_to_hsv_cv(uint8_t b, uint8_t g, uint8_t r, float& h, float& s, float& v) {
    float bf = b, gf = g, rf = r;
    float mx = std::max({rf, gf, bf});
    float mn = std::min({rf, gf, bf});
    float d = mx - mn;
    v = mx;
    s = (mx > 1e-6f) ? (255.0f * d / mx) : 0.0f;
    if (d <= 1e-6f) h = 0.0f;
    else if (std::abs(mx - rf) < 1e-6f) {
        float t = std::fmod((gf - bf) / d, 6.0f);
        if (t < 0.0f) t += 6.0f;
        h = 30.0f * t;
    } else if (std::abs(mx - gf) < 1e-6f) {
        h = 30.0f * ((bf - rf) / d + 2.0f);
    } else {
        h = 30.0f * ((rf - gf) / d + 4.0f);
    }
}

inline std::array<float, 3> bgr_to_lab_cv(uint8_t b, uint8_t g, uint8_t r) {
    const auto& lut = srgb_to_lin_lut();
    float rl = lut[r], gl = lut[g], bl = lut[b];
    float x = (0.412453f * rl + 0.357580f * gl + 0.180423f * bl) / 0.950456f;
    float y = (0.212671f * rl + 0.715160f * gl + 0.072169f * bl);
    float z = (0.019334f * rl + 0.119193f * gl + 0.950227f * bl) / 1.088754f;
    auto f = [](float t) { return (t > 0.008856f) ? std::cbrt(t) : (7.787f * t + 16.0f / 116.0f); };
    float fx = f(x), fy = f(y), fz = f(z);
    float ls = (y > 0.008856f) ? (116.0f * fy - 16.0f) : (903.3f * y);
    return {ls * 2.55f, 500.0f * (fx - fy) + 128.0f, 200.0f * (fy - fz) + 128.0f};
}

inline float median_f32(std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(mid), v.end());
    float hi = v[mid];
    if (v.size() & 1) return hi;
    float lo = *std::max_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(mid));
    return 0.5f * (lo + hi);
}

inline bool extract_jersey_lab_ptr(const uint8_t* bgr, size_t w, size_t h, const RawBox& box, std::array<float, 3>& out, size_t step = 2) {
    double bw = box[2] - box[0], bh = box[3] - box[1];
    if (bw <= 0.0 || bh <= 0.0 || !bgr || w == 0 || h == 0) return false;
    size_t x1 = static_cast<size_t>(std::max(0.0, (box[0] + 0.25 * bw) * w));
    size_t x2 = static_cast<size_t>(std::min(static_cast<double>(w), (box[2] - 0.25 * bw) * w));
    size_t y1 = static_cast<size_t>(std::max(0.0, (box[1] + 0.16 * bh) * h));
    size_t y2 = static_cast<size_t>(std::min(static_cast<double>(h), (box[1] + 0.44 * bh) * h));
    if (x2 <= x1 + 1 || y2 <= y1 + 1) return false;

    size_t st = std::max<size_t>(1, step);
    size_t est = ((x2 - x1 + st - 1) / st) * ((y2 - y1 + st - 1) / st);
    std::vector<float> ngl, nga, ngb, al, aa, ab;
    ngl.reserve(est); nga.reserve(est); ngb.reserve(est);
    al.reserve(est); aa.reserve(est); ab.reserve(est);

    for (size_t y = y1; y < y2; y += st) {
        size_t ro = y * w * 3;
        for (size_t x = x1; x < x2; x += st) {
            size_t p = ro + x * 3;
            uint8_t b = bgr[p], g = bgr[p + 1], r = bgr[p + 2];
            float hv, sv, vv;
            bgr_to_hsv_cv(b, g, r, hv, sv, vv);
            auto lab = bgr_to_lab_cv(b, g, r);
            al.push_back(lab[0]); aa.push_back(lab[1]); ab.push_back(lab[2]);
            if (!(hv >= 32.0f && hv <= 92.0f && sv >= 42.0f && vv >= 35.0f)) {
                ngl.push_back(lab[0]); nga.push_back(lab[1]); ngb.push_back(lab[2]);
            }
        }
    }
    if (al.empty()) return false;
    size_t min_ng = std::max<size_t>(4, static_cast<size_t>(0.20 * al.size()));
    float ml, ma, mb;
    if (ngl.size() >= min_ng) {
        ml = median_f32(ngl); ma = median_f32(nga); mb = median_f32(ngb);
    } else {
        ml = median_f32(al); ma = median_f32(aa); mb = median_f32(ab);
    }
    out = {ml * 0.85f, (ma - 128.0f) * 1.25f, (mb - 128.0f) * 1.25f};
    return true;
}

inline bool extract_jersey_lab(const KfFrame& frm, const RawBox& box, std::array<float, 3>& out) {
    return extract_jersey_lab_ptr(frm.bgr.data(), frm.w, frm.h, box, out, 1);
}

inline float dist_sq3(const std::array<float, 3>& a, const std::array<float, 3>& b) {
    float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

inline void kmeans2(const std::vector<std::array<float, 3>>& feats, const std::array<float, 3>* init, int iters,
                    std::vector<int>& labels, std::array<float, 3> centers[2]) {
    size_t n = feats.size();
    if (init) { centers[0] = init[0]; centers[1] = init[1]; }
    else {
        // Outlier-resistant quantile initialization along max-variance Lab axis
        // (prevents goalkeeper/referee outliers from hijacking initial cluster centers)
        std::array<float, 3> mean{0, 0, 0}, var{0, 0, 0};
        for (const auto& f : feats) { mean[0] += f[0]; mean[1] += f[1]; mean[2] += f[2]; }
        mean[0] /= n; mean[1] /= n; mean[2] /= n;
        for (const auto& f : feats) {
            for (int c = 0; c < 3; ++c) { float d = f[c] - mean[c]; var[c] += d * d; }
        }
        int axis = (var[1] >= var[0] && var[1] >= var[2]) ? 1 : ((var[2] >= var[0]) ? 2 : 0);
        std::vector<size_t> ord(n);
        for (size_t i = 0; i < n; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return feats[a][axis] < feats[b][axis]; });
        centers[0] = feats[ord[n * 15 / 100]];
        centers[1] = feats[ord[std::min(n - 1, n * 85 / 100)]];
    }

    labels.assign(n, 0);
    for (int it = 0; it < iters; ++it) {
        bool changed = false;
        std::array<float, 3> s0{0, 0, 0}, s1{0, 0, 0};
        size_t n0 = 0, n1 = 0;
        for (size_t i = 0; i < n; ++i) {
            int l = (dist_sq3(feats[i], centers[1]) < dist_sq3(feats[i], centers[0])) ? 1 : 0;
            if (l != labels[i]) { changed = true; labels[i] = l; }
            if (l == 0) { s0[0] += feats[i][0]; s0[1] += feats[i][1]; s0[2] += feats[i][2]; ++n0; }
            else { s1[0] += feats[i][0]; s1[1] += feats[i][1]; s1[2] += feats[i][2]; ++n1; }
        }
        if (n0 > 0) centers[0] = {s0[0] / n0, s0[1] / n0, s0[2] / n0};
        if (n1 > 0) centers[1] = {s1[0] / n1, s1[1] / n1, s1[2] / n1};
        if (!changed && it > 0) break;
    }
}

inline std::unordered_map<size_t, std::vector<const char*>> classify_keyframe_teams_from_labs(
    const std::unordered_map<size_t, std::vector<RawBox>>& kf_players,
    const std::unordered_map<size_t, std::vector<LabFeat>>& kf_labs,
    const std::vector<size_t>& cuts,
    size_t n_frames) {
    std::unordered_map<size_t, std::vector<const char*>> result;
    struct Item { size_t f_idx, b_idx; std::array<float, 3> feat; };
    std::vector<Item> all_items;
    all_items.reserve(kf_players.size() * 14);
    for (const auto& [f, boxes] : kf_players) {
        result[f].assign(boxes.size(), "P");
        auto lit = kf_labs.find(f);
        if (lit == kf_labs.end()) continue;
        const auto& labs = lit->second;
        size_t lim = std::min(boxes.size(), labs.size());
        for (size_t bi = 0; bi < lim; ++bi) {
            if (labs[bi].valid) all_items.push_back({f, bi, labs[bi].lab});
        }
    }
    if (all_items.size() < 4) return result;

    std::vector<std::array<float, 3>> all_feats;
    all_feats.reserve(all_items.size());
    for (const auto& it : all_items) all_feats.push_back(it.feat);

    std::vector<int> dummy_l;
    std::array<float, 3> gc[2];
    kmeans2(all_feats, nullptr, 12, dummy_l, gc);
    auto k0 = std::make_tuple(gc[0][1], gc[0][2], gc[0][0]);
    auto k1 = std::make_tuple(gc[1][1], gc[1][2], gc[1][0]);
    if (k0 > k1) std::swap(gc[0], gc[1]);

    std::vector<size_t> f2s(std::max<size_t>(1, n_frames), 0);
    for (size_t s = 0; s + 1 < cuts.size(); ++s) {
        size_t a = std::min(cuts[s], f2s.size());
        size_t b = std::min(cuts[s + 1], f2s.size());
        for (size_t i = a; i < b; ++i) f2s[i] = s;
    }

    std::unordered_map<size_t, std::vector<Item>> buckets;
    for (const auto& it : all_items) buckets[f2s[std::min(it.f_idx, f2s.size() - 1)]].push_back(it);

    for (auto& [sid, bkt] : buckets) {
        std::vector<std::array<float, 3>> feats;
        feats.reserve(bkt.size());
        for (const auto& it : bkt) feats.push_back(it.feat);
        std::vector<int> labels;
        std::array<float, 3> centers[2];
        if (feats.size() >= 12) {
            kmeans2(feats, gc, 8, labels, centers);
            float d_same = std::sqrt(dist_sq3(centers[0], gc[0])) + std::sqrt(dist_sq3(centers[1], gc[1]));
            float d_swap = std::sqrt(dist_sq3(centers[0], gc[1])) + std::sqrt(dist_sq3(centers[1], gc[0]));
            if (d_swap < d_same) {
                for (int& l : labels) l = 1 - l;
                std::swap(centers[0], centers[1]);
            }
        } else {
            centers[0] = gc[0]; centers[1] = gc[1];
            labels.resize(feats.size());
            for (size_t i = 0; i < feats.size(); ++i) {
                labels[i] = (dist_sq3(feats[i], gc[1]) < dist_sq3(feats[i], gc[0])) ? 1 : 0;
            }
        }
        std::vector<float> dists(feats.size()), sd(feats.size());
        for (size_t i = 0; i < feats.size(); ++i) {
            dists[i] = std::sqrt(dist_sq3(feats[i], centers[labels[i]]));
            sd[i] = dists[i];
        }
        float med_d = sd.empty() ? 15.0f : median_f32(sd);
        float ref_thr = std::max(44.0f, 2.5f * med_d);
        for (size_t i = 0; i < bkt.size(); ++i) {
            result[bkt[i].f_idx][bkt[i].b_idx] = (dists[i] > ref_thr) ? "REF" : (labels[i] == 0 ? "A" : "B");
        }
    }
    return result;
}

inline std::unordered_map<size_t, std::vector<const char*>> classify_keyframe_teams(
    const std::unordered_map<size_t, std::vector<RawBox>>& kf_players,
    const std::unordered_map<size_t, KfFrame>& kf_frames,
    const std::vector<size_t>& cuts,
    size_t n_frames) {
    std::unordered_map<size_t, std::vector<const char*>> result;
    std::vector<size_t> keys;
    keys.reserve(kf_players.size());
    for (const auto& [f, boxes] : kf_players) {
        result[f].assign(boxes.size(), "P");
        keys.push_back(f);
    }

    struct Item { size_t f_idx, b_idx; std::array<float, 3> feat; };
    std::vector<std::vector<Item>> per_key(keys.size());

    #pragma omp parallel for schedule(dynamic, 16) if(keys.size() >= 32)
    for (int64_t ki = 0; ki < static_cast<int64_t>(keys.size()); ++ki) {
        size_t f_idx = keys[ki];
        auto fit = kf_frames.find(f_idx);
        if (fit == kf_frames.end()) continue;
        const auto& boxes = kf_players.at(f_idx);
        auto& loc = per_key[ki];
        for (size_t bi = 0; bi < boxes.size(); ++bi) {
            std::array<float, 3> feat;
            if (extract_jersey_lab(fit->second, boxes[bi], feat)) {
                loc.push_back({f_idx, bi, feat});
            }
        }
    }

    std::vector<Item> all_items;
    for (auto& v : per_key) {
        all_items.insert(all_items.end(), v.begin(), v.end());
    }
    if (all_items.size() < 4) return result;

    std::vector<std::array<float, 3>> all_feats;
    all_feats.reserve(all_items.size());
    for (const auto& it : all_items) all_feats.push_back(it.feat);

    std::vector<int> dummy_l;
    std::array<float, 3> gc[2];
    kmeans2(all_feats, nullptr, 12, dummy_l, gc);
    auto k0 = std::make_tuple(gc[0][1], gc[0][2], gc[0][0]);
    auto k1 = std::make_tuple(gc[1][1], gc[1][2], gc[1][0]);
    if (k0 > k1) std::swap(gc[0], gc[1]);

    std::vector<size_t> f2s(std::max<size_t>(1, n_frames), 0);
    for (size_t s = 0; s + 1 < cuts.size(); ++s) {
        size_t a = std::min(cuts[s], f2s.size());
        size_t b = std::min(cuts[s + 1], f2s.size());
        for (size_t i = a; i < b; ++i) f2s[i] = s;
    }

    std::unordered_map<size_t, std::vector<Item>> buckets;
    for (const auto& it : all_items) buckets[f2s[std::min(it.f_idx, f2s.size() - 1)]].push_back(it);

    for (auto& [sid, bkt] : buckets) {
        std::vector<std::array<float, 3>> feats;
        feats.reserve(bkt.size());
        for (const auto& it : bkt) feats.push_back(it.feat);
        std::vector<int> labels;
        std::array<float, 3> centers[2];
        if (feats.size() >= 12) {
            kmeans2(feats, gc, 8, labels, centers);
            float d_same = std::sqrt(dist_sq3(centers[0], gc[0])) + std::sqrt(dist_sq3(centers[1], gc[1]));
            float d_swap = std::sqrt(dist_sq3(centers[0], gc[1])) + std::sqrt(dist_sq3(centers[1], gc[0]));
            if (d_swap < d_same) {
                for (int& l : labels) l = 1 - l;
                std::swap(centers[0], centers[1]);
            }
        } else {
            centers[0] = gc[0]; centers[1] = gc[1];
            labels.resize(feats.size());
            for (size_t i = 0; i < feats.size(); ++i) {
                labels[i] = (dist_sq3(feats[i], gc[1]) < dist_sq3(feats[i], gc[0])) ? 1 : 0;
            }
        }
        std::vector<float> dists(feats.size()), sd(feats.size());
        for (size_t i = 0; i < feats.size(); ++i) {
            dists[i] = std::sqrt(dist_sq3(feats[i], centers[labels[i]]));
            sd[i] = dists[i];
        }
        float med_d = sd.empty() ? 15.0f : median_f32(sd);
        float ref_thr = std::max(44.0f, 2.5f * med_d);
        for (size_t i = 0; i < bkt.size(); ++i) {
            result[bkt[i].f_idx][bkt[i].b_idx] = (dists[i] > ref_thr) ? "REF" : (labels[i] == 0 ? "A" : "B");
        }
    }
    return result;
}

inline void smooth_teams_by_track(std::vector<FrameEntry>& timeline) {
    struct KeyHash {
        size_t operator()(const std::pair<size_t, int>& p) const {
            return std::hash<size_t>()(p.first) ^ (std::hash<int>()(p.second) << 1);
        }
    };
    std::unordered_map<std::pair<size_t, int>, std::unordered_map<std::string, size_t>, KeyHash> votes;
    size_t epoch = 0;
    std::unordered_set<int> prev_tids;
    std::vector<size_t> frame_epochs;
    frame_epochs.reserve(timeline.size());

    for (const auto& f : timeline) {
        std::unordered_set<int> cur_tids;
        for (const auto& p : f.players) cur_tids.insert(p.id);
        if (!prev_tids.empty() && !cur_tids.empty()) {
            bool overlap = false;
            for (int tid : cur_tids) if (prev_tids.count(tid)) { overlap = true; break; }
            if (!overlap) ++epoch;
        }
        prev_tids = std::move(cur_tids);
        frame_epochs.push_back(epoch);
        for (const auto& p : f.players) votes[{epoch, p.id}][p.team]++;
    }

    std::unordered_map<std::pair<size_t, int>, std::string, KeyHash> best;
    for (const auto& [k, vb] : votes) {
        std::string bt = "P";
        std::pair<int, size_t> bsc = {-1, 0};
        for (const auto& [tm, cnt] : vb) {
            std::pair<int, size_t> sc = {tm != "P" ? 1 : 0, cnt};
            if (sc > bsc) { bsc = sc; bt = tm; }
        }
        best[k] = bt;
    }

    for (size_t i = 0; i < timeline.size(); ++i) {
        auto& f = timeline[i];
        size_t ep = frame_epochs[i];
        for (size_t j = 0; j < f.players.size(); ++j) {
            auto it = best.find({ep, f.players[j].id});
            if (it != best.end()) {
                f.players[j].team = it->second;
                if (j < f.players_img.size()) f.players_img[j].team = it->second;
            }
        }
    }
}

} // namespace pv
