#pragma once

#include "config.hpp"
#include "json.hpp"
#include "types.hpp"

#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace pv {

using json = nlohmann::json;

inline json compute_match_summary(const std::vector<FrameEntry>& timeline) {
    size_t total = timeline.size();
    size_t ok_frames = 0;
    std::unordered_map<int, double> dist_m;
    std::unordered_map<int, std::pair<double, double>> last_pos;

    for (const auto& f : timeline) {
        if (f.radar_status == "OK") ++ok_frames;
        for (const auto& p : f.players) {
            auto it = last_pos.find(p.id);
            if (it != last_pos.end()) {
                double d = std::hypot(p.x - it->second.first, p.y - it->second.second);
                if (d < 1.5) dist_m[p.id] += d;
            }
            last_pos[p.id] = {p.x, p.y};
        }
    }

    json dm = json::object();
    for (const auto& [k, v] : dist_m) {
        dm[std::to_string(k)] = round_n(v, 1);
    }
    return {
        {"total_frames", total},
        {"radar_ok_pct", round_n((static_cast<double>(ok_frames) / std::max<size_t>(1, total)) * 100.0, 1)},
        {"tracked_players", dist_m.size()},
        {"distances_m", dm},
    };
}

inline double compute_temporal_jitter_px(const std::vector<FrameEntry>& timeline, double ref_size = 320.0) {
    if (timeline.size() < 3) return 0.0;
    std::vector<std::unordered_map<int, std::pair<double, double>>> fm(timeline.size());
    for (size_t i = 0; i < timeline.size(); ++i) {
        for (const auto& k : timeline[i].kpts_img) {
            fm[i][k.id] = {k.nx * ref_size, k.ny * ref_size};
        }
    }
    double sum = 0.0;
    size_t cnt = 0;
    for (size_t i = 1; i + 1 < fm.size(); ++i) {
        for (const auto& [kid, cur] : fm[i]) {
            auto ip = fm[i - 1].find(kid);
            auto in = fm[i + 1].find(kid);
            if (ip != fm[i - 1].end() && in != fm[i + 1].end()) {
                double ax = (in->second.first - cur.first) - (cur.first - ip->second.first);
                double ay = (in->second.second - cur.second) - (cur.second - ip->second.second);
                sum += std::hypot(ax, ay);
                ++cnt;
            }
        }
    }
    return cnt == 0 ? 0.0 : round_n(sum / static_cast<double>(cnt), 2);
}

inline json evaluate_timeline_against_gt(const AnalysisResult& result, const json& user_gt, double ref_size = 320.0) {
    json empty = {
        {"gt_frames_count", 0}, {"gt_pts_total", 0}, {"gt_pts_matched", 0},
        {"gt_recall_pct", nullptr}, {"gt_mean_px", nullptr}, {"gt_pck5_pct", nullptr}, {"gt_pck10_pct", nullptr},
    };
    if (!user_gt.contains("frames") || !user_gt["frames"].is_object() || user_gt["frames"].empty()) return empty;

    std::unordered_map<size_t, const FrameEntry*> by_f;
    for (const auto& f : result.timeline) by_f[f.frame] = &f;
    bool is_legacy = (result.schema == "legacy39");
    const auto& cmap = native33_to_legacy39();

    std::vector<double> errs;
    size_t total = 0, matched = 0, nf = 0;
    for (const auto& [f_str, pts_val] : user_gt["frames"].items()) {
        if (!pts_val.is_object() || pts_val.empty()) continue;
        ++nf;
        size_t f_idx = 0;
        try { f_idx = std::stoull(f_str); } catch (...) { continue; }
        std::unordered_map<int, std::pair<double, double>> pmap;
        auto itf = by_f.find(f_idx);
        if (itf != by_f.end()) {
            for (const auto& k : itf->second->kpts_img) pmap[k.id] = {k.nx, k.ny};
        }
        for (const auto& [k_str, coords] : pts_val.items()) {
            if (!coords.is_array() || coords.size() < 2) continue;
            int k33 = 0;
            try { k33 = std::stoi(k_str); } catch (...) { continue; }
            ++total;
            int lid = k33;
            if (is_legacy) {
                auto mit = cmap.find(k33);
                if (mit != cmap.end()) lid = mit->second;
            }
            auto pit = pmap.find(lid);
            if (pit != pmap.end()) {
                double gx = coords[0].get<double>(), gy = coords[1].get<double>();
                errs.push_back(std::hypot((pit->second.first - gx) * ref_size, (pit->second.second - gy) * ref_size));
                ++matched;
            }
        }
    }
    if (total == 0) return empty;
    double recall = round_n((static_cast<double>(matched) / total) * 100.0, 1);
    if (errs.empty()) {
        return {
            {"gt_frames_count", nf}, {"gt_pts_total", total}, {"gt_pts_matched", 0},
            {"gt_recall_pct", 0.0}, {"gt_mean_px", 99.9}, {"gt_pck5_pct", 0.0}, {"gt_pck10_pct", 0.0},
        };
    }
    double sum = 0.0;
    size_t c5 = 0, c10 = 0;
    for (double e : errs) { sum += e; if (e <= 5.0) ++c5; if (e <= 10.0) ++c10; }
    double n = static_cast<double>(errs.size());
    return {
        {"gt_frames_count", nf}, {"gt_pts_total", total}, {"gt_pts_matched", matched},
        {"gt_recall_pct", recall},
        {"gt_mean_px", round_n(sum / n, 2)},
        {"gt_pck5_pct", round_n((c5 / n) * 100.0, 1)},
        {"gt_pck10_pct", round_n((c10 / n) * 100.0, 1)},
    };
}

} // namespace pv
