#pragma once

#include "bounded_queue.hpp"
#include "config.hpp"
#include "ov_c_api.hpp"
#include "pitch_detector.hpp"
#include "team_classifier.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pv {

class PVDetPlayerDetectorOV {
public:
    fs::path model_xml;
    std::string active_devices;
    size_t img_w = 960;
    size_t img_h = 544;
    double inv_w = 1.0 / 960.0;
    double inv_h = 1.0 / 544.0;
    float logit_thresh = 0.0f;
    float iou_thresh = 0.55f;
    size_t max_det = 45;
    std::vector<ov::AcceleratorEngine> engines;

    PVDetPlayerDetectorOV(const fs::path& xml, const std::string& device = "GPU",
                          float conf_thresh = 0.35f, float iou_t = 0.55f, size_t max_d = 45)
        : model_xml(resolve_fused_xml(xml)), iou_thresh(iou_t), max_det(max_d) {
        float p = std::clamp(conf_thresh, 1e-5f, 1.0f - 1e-5f);
        logit_thresh = std::log(p / (1.0f - p));

        auto core = ov::Core::shared();
        auto model = core->read_model_u8_bgr_ppp(model_xml);
        img_h = model.img_h;
        img_w = model.img_w;
        inv_w = 1.0 / static_cast<double>(img_w);
        inv_h = 1.0 / static_cast<double>(img_h);
        engines = ov::compile_work_stealing_engines(*core, model, device);
        for (size_t i = 0; i < engines.size(); ++i) {
            if (i > 0) active_devices += "+";
            active_devices += engines[i].device_name;
        }
        std::fprintf(stderr, "[PVDetPlayerDetectorOV] Loaded %s on %s (%zux%zu)\n",
                     path_to_utf8(model_xml.filename()).c_str(), active_devices.c_str(), img_w, img_h);
        std::fflush(stderr);
    }

    std::vector<RawBox> decode_outputs(const float* boxes_raw, const float* logits_raw, size_t n) const {
        struct Cand {
            float x1, y1, x2, y2, score;
        };
        std::vector<Cand> cands;
        const float fw = static_cast<float>(img_w);
        const float fh = static_cast<float>(img_h);
        for (size_t i = 0; i < n; ++i) {
            float l = logits_raw[i];
            if (l >= logit_thresh) {
                float s = 1.0f / (1.0f + std::exp(-std::clamp(l, -20.0f, 20.0f)));
                const float* b = boxes_raw + i * 4;
                cands.push_back({
                    std::clamp(b[0], 0.0f, fw),
                    std::clamp(b[1], 0.0f, fh),
                    std::clamp(b[2], 0.0f, fw),
                    std::clamp(b[3], 0.0f, fh),
                    s,
                });
            }
        }
        if (cands.empty()) return {};
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
        if (cands.size() > 400) cands.resize(400);

        std::vector<float> areas(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            areas[i] = std::max(0.0f, cands[i].x2 - cands[i].x1) * std::max(0.0f, cands[i].y2 - cands[i].y1);
        }

        std::vector<bool> suppressed(cands.size(), false);
        std::vector<RawBox> out;
        out.reserve(std::min(max_det, cands.size()));

        for (size_t i = 0; i < cands.size() && out.size() < max_det; ++i) {
            if (suppressed[i]) continue;
            const auto& ci = cands[i];
            for (size_t j = i + 1; j < cands.size(); ++j) {
                if (suppressed[j]) continue;
                const auto& cj = cands[j];
                float xx1 = std::max(ci.x1, cj.x1);
                float yy1 = std::max(ci.y1, cj.y1);
                float xx2 = std::min(ci.x2, cj.x2);
                float yy2 = std::min(ci.y2, cj.y2);
                float inter = std::max(0.0f, xx2 - xx1) * std::max(0.0f, yy2 - yy1);
                float iou = inter / (areas[i] + areas[j] - inter + 1e-7f);
                if (iou > iou_thresh) suppressed[j] = true;
            }
            if ((ci.x2 - ci.x1) < 2.0f || (ci.y2 - ci.y1) < 4.0f) continue;
            out.push_back({
                round_n(ci.x1 * inv_w, 4),
                round_n(ci.y1 * inv_h, 4),
                round_n(ci.x2 * inv_w, 4),
                round_n(ci.y2 * inv_h, 4),
                round_n(ci.score, 3),
            });
        }
        return out;
    }

    std::vector<std::thread> spawn_consumers(
        const std::shared_ptr<BoundedQueue<QueueItem>>& q,
        const std::shared_ptr<std::mutex>& out_mu,
        const std::shared_ptr<std::unordered_map<size_t, std::vector<RawBox>>>& outputs,
        const std::shared_ptr<std::unordered_map<size_t, std::vector<LabFeat>>>& out_labs,
        const std::shared_ptr<InferStats>& stats,
        const std::shared_ptr<std::mutex>& err_mu,
        const std::shared_ptr<std::string>& err_msg) const {
        std::vector<std::thread> threads;
        for (const auto& eng : engines) {
            auto compiled = eng.compiled;
            size_t n_ireq = std::max<size_t>(1, eng.n_ireq);
            threads.emplace_back([this, compiled, n_ireq, q, out_mu, outputs, out_labs, stats, err_mu, err_msg]() {
                try {
                    std::vector<ov::InferRequest> reqs;
                    reqs.reserve(n_ireq);
                    for (size_t i = 0; i < n_ireq; ++i) reqs.push_back(compiled->create_infer_request());
                    std::vector<std::vector<uint8_t>> slot_bgr(n_ireq);
                    std::deque<std::pair<size_t, size_t>> in_flight;
                    std::deque<size_t> free_slots;
                    for (size_t i = 0; i < n_ireq; ++i) free_slots.push_back(i);

                    auto harvest = [&](size_t slot, size_t done_idx) {
                        reqs[slot].wait();
                        auto dt = Clock::now();
                        auto boxes_v = reqs[slot].get_output_view(0);
                        auto logits_v = reqs[slot].get_output_view(1);
                        auto decoded = decode_outputs(boxes_v.data, logits_v.data, logits_v.count);
                        std::vector<LabFeat> labs;
                        if (out_labs && !decoded.empty() && slot_bgr[slot].size() >= img_w * img_h * 3) {
                            labs.resize(decoded.size());
                            for (size_t bi = 0; bi < decoded.size(); ++bi) {
                                std::array<float, 3> f;
                                if (extract_jersey_lab_ptr(slot_bgr[slot].data(), img_w, img_h, decoded[bi], f, 2)) {
                                    labs[bi] = {true, f};
                                }
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(*out_mu);
                            (*outputs)[done_idx] = std::move(decoded);
                            if (out_labs) (*out_labs)[done_idx] = std::move(labs);
                        }
                        if (stats) {
                            std::lock_guard<std::mutex> lk(stats->mu);
                            stats->done.emplace_back(done_idx, dt);
                        }
                    };

                    QueueItem item;
                    while (q->pop(item)) {
                        if (free_slots.empty()) {
                            auto [slot, done_idx] = in_flight.front();
                            in_flight.pop_front();
                            harvest(slot, done_idx);
                            free_slots.push_back(slot);
                        }
                        size_t slot = free_slots.front();
                        free_slots.pop_front();
                        reqs[slot].set_input_u8(0, item.data.data(), item.data.size());
                        slot_bgr[slot] = std::move(item.data);
                        if (stats) {
                            std::lock_guard<std::mutex> lk(stats->mu);
                            stats->submit.emplace_back(item.frame_idx, Clock::now());
                        }
                        reqs[slot].start_async();
                        in_flight.emplace_back(slot, item.frame_idx);
                    }
                    while (!in_flight.empty()) {
                        auto [slot, done_idx] = in_flight.front();
                        in_flight.pop_front();
                        harvest(slot, done_idx);
                    }
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(*err_mu);
                    if (err_msg->empty()) *err_msg = e.what();
                }
            });
        }
        return threads;
    }

    static std::shared_ptr<PVDetPlayerDetectorOV> get_shared(const fs::path& xml, const std::string& device = "GPU") {
        static std::mutex mu;
        static std::map<std::pair<std::string, std::string>, std::shared_ptr<PVDetPlayerDetectorOV>> cache;
        fs::path resolved = resolve_fused_xml(xml);
        std::string dev_u = device;
        std::transform(dev_u.begin(), dev_u.end(), dev_u.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        auto key = std::make_pair(path_to_utf8(resolved), dev_u);
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        auto det = std::make_shared<PVDetPlayerDetectorOV>(resolved, dev_u);
        cache.emplace(std::move(key), det);
        return det;
    }
};

} // namespace pv
