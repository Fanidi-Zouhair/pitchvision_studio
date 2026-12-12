#pragma once

#include "bounded_queue.hpp"
#include "config.hpp"
#include "ov_c_api.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pv {

struct QueueItem {
    size_t frame_idx = 0;
    std::vector<uint8_t> data;
};

class PitchPoseDetectorOV {
public:
    fs::path xml_path;
    std::string active_devices;
    size_t img_w = 0;
    size_t img_h = 0;
    size_t num_outputs = 0;
    size_t num_kpts = 33;
    bool is_v2_raw_simcc = false;
    size_t bins_x = 0;
    size_t bins_y = 0;
    float inv_tau = 1.0f / 0.09f;
    int k_radius = 16;
    std::vector<ov::AcceleratorEngine> engines;

    PitchPoseDetectorOV(const fs::path& orig_xml, const std::string& device = "GPU", float simcc_tau = 0.09f, int kr = 16)
        : xml_path(resolve_fused_xml(orig_xml)), inv_tau(1.0f / simcc_tau), k_radius(kr) {
        auto core = ov::Core::shared();
        auto model = core->read_model_u8_bgr_ppp(xml_path);
        img_h = model.img_h;
        img_w = model.img_w;
        engines = ov::compile_work_stealing_engines(*core, model, device);
        for (size_t i = 0; i < engines.size(); ++i) {
            if (i > 0) active_devices += "+";
            active_devices += engines[i].device_name;
        }
        const auto& primary = engines[0].compiled;
        num_outputs = primary->outputs_size();
        auto s0 = primary->output_shape(0);
        num_kpts = s0.size() > 1 ? static_cast<size_t>(s0[1]) : 33;
        is_v2_raw_simcc = (num_outputs == 3);
        if (is_v2_raw_simcc) {
            bins_x = static_cast<size_t>(s0.back());
            auto s1 = primary->output_shape(1);
            bins_y = static_cast<size_t>(s1.back());
        }
        std::fprintf(stderr, "[PitchPoseDetectorOV] Loaded %s on %s (%zux%zu, kpts=%zu, raw_simcc=%d)\n",
                     path_to_utf8(xml_path.filename()).c_str(), active_devices.c_str(),
                     img_w, img_h, num_kpts, is_v2_raw_simcc ? 1 : 0);
        std::fflush(stderr);
    }

    static inline float local_exp_1d(const float* logits, size_t n_bins, float inv_t, int kr) {
        float max_v = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < n_bins; ++i) {
            float s = logits[i] * inv_t;
            if (s > max_v) max_v = s;
        }
        // Stack buffer for common <= 1024 bin SimCC heads (zero heap alloc!)
        float stack_probs[1024];
        std::vector<float> heap_probs;
        float* probs = stack_probs;
        if (n_bins > 1024) {
            heap_probs.resize(n_bins);
            probs = heap_probs.data();
        }
        float sum_p = 0.0f;
        size_t peak_idx = 0;
        float peak_p = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < n_bins; ++i) {
            float p = std::exp(logits[i] * inv_t - max_v);
            probs[i] = p;
            sum_p += p;
            if (p > peak_p) {
                peak_p = p;
                peak_idx = i;
            }
        }
        float inv_sum = 1.0f / (sum_p + 1e-8f);
        size_t lo = static_cast<size_t>(std::max(0, static_cast<int>(peak_idx) - kr));
        size_t hi = std::min(n_bins - 1, peak_idx + static_cast<size_t>(kr));
        float w_sum = 0.0f, wx_sum = 0.0f;
        for (size_t i = lo; i <= hi; ++i) {
            float w = probs[i] * inv_sum;
            w_sum += w;
            wx_sum += w * static_cast<float>(i);
        }
        float exp_bin = wx_sum / (w_sum + 1e-8f);
        return exp_bin / static_cast<float>(std::max<size_t>(1, n_bins - 1));
    }

    KptMap extract_kpts(const ov::InferRequest& req, size_t w, size_t h) const {
        KptMap kpts;
        const float wf = static_cast<float>(w);
        const float hf = static_cast<float>(h);
        if (is_v2_raw_simcc) {
            auto lx = req.get_output_view(0);
            auto ly = req.get_output_view(1);
            auto vl = req.get_output_view(2);
            for (size_t i = 0; i < num_kpts; ++i) {
                float logit = std::clamp(vl.data[i], -40.0f, 40.0f);
                float prob = 1.0f / (1.0f + std::exp(-logit));
                if (prob < CONF_THRESHOLD) continue;
                float nx = local_exp_1d(lx.data + i * bins_x, bins_x, inv_tau, k_radius);
                float ny = local_exp_1d(ly.data + i * bins_y, bins_y, inv_tau, k_radius);
                kpts.emplace(static_cast<int>(i) + 1, KptVal{
                    std::clamp(nx * wf, 0.0f, wf - 1.0f),
                    std::clamp(ny * hf, 0.0f, hf - 1.0f),
                    prob
                });
            }
        } else {
            auto coords = req.get_output_view(0);
            auto vl = req.get_output_view(1);
            for (size_t i = 0; i < num_kpts; ++i) {
                float logit = std::clamp(vl.data[i], -40.0f, 40.0f);
                float prob = 1.0f / (1.0f + std::exp(-logit));
                if (prob < CONF_THRESHOLD) continue;
                float nx = coords.data[i * 2];
                float ny = coords.data[i * 2 + 1];
                kpts.emplace(static_cast<int>(i) + 1, KptVal{
                    std::clamp(nx * wf, 0.0f, wf - 1.0f),
                    std::clamp(ny * hf, 0.0f, hf - 1.0f),
                    prob
                });
            }
        }
        return kpts;
    }

    std::vector<std::thread> spawn_consumers(
        const std::shared_ptr<BoundedQueue<QueueItem>>& q,
        const std::shared_ptr<std::mutex>& out_mu,
        const std::shared_ptr<std::unordered_map<size_t, KptMap>>& outputs,
        size_t w,
        size_t h,
        const std::shared_ptr<InferStats>& stats,
        const std::shared_ptr<std::mutex>& err_mu,
        const std::shared_ptr<std::string>& err_msg) const {
        std::vector<std::thread> threads;
        for (const auto& eng : engines) {
            auto compiled = eng.compiled;
            size_t n_ireq = std::max<size_t>(1, eng.n_ireq);
            threads.emplace_back([this, compiled, n_ireq, q, out_mu, outputs, w, h, stats, err_mu, err_msg]() {
                try {
                    std::vector<ov::InferRequest> reqs;
                    reqs.reserve(n_ireq);
                    for (size_t i = 0; i < n_ireq; ++i) reqs.push_back(compiled->create_infer_request());
                    std::deque<std::pair<size_t, size_t>> in_flight;
                    std::deque<size_t> free_slots;
                    for (size_t i = 0; i < n_ireq; ++i) free_slots.push_back(i);

                    QueueItem item;
                    while (q->pop(item)) {
                        if (free_slots.empty()) {
                            auto [slot, done_idx] = in_flight.front();
                            in_flight.pop_front();
                            reqs[slot].wait();
                            auto dt = Clock::now();
                            auto kpts = extract_kpts(reqs[slot], w, h);
                            {
                                std::lock_guard<std::mutex> lk(*out_mu);
                                (*outputs)[done_idx] = std::move(kpts);
                            }
                            if (stats) {
                                std::lock_guard<std::mutex> lk(stats->mu);
                                stats->done.emplace_back(done_idx, dt);
                            }
                            free_slots.push_back(slot);
                        }
                        size_t slot = free_slots.front();
                        free_slots.pop_front();
                        reqs[slot].set_input_u8(0, item.data.data(), item.data.size());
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
                        reqs[slot].wait();
                        auto dt = Clock::now();
                        auto kpts = extract_kpts(reqs[slot], w, h);
                        {
                            std::lock_guard<std::mutex> lk(*out_mu);
                            (*outputs)[done_idx] = std::move(kpts);
                        }
                        if (stats) {
                            std::lock_guard<std::mutex> lk(stats->mu);
                            stats->done.emplace_back(done_idx, dt);
                        }
                    }
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(*err_mu);
                    if (err_msg->empty()) *err_msg = e.what();
                }
            });
        }
        return threads;
    }
};

class EnsemblePitchDetectorOV {
public:
    std::vector<std::shared_ptr<PitchPoseDetectorOV>> detectors;
    std::vector<float> weights;
    size_t num_kpts = 33;

    EnsemblePitchDetectorOV(const std::vector<std::pair<fs::path, float>>& weighted_xmls, const std::string& device = "GPU") {
        for (const auto& [p, w] : weighted_xmls) {
            detectors.push_back(std::make_shared<PitchPoseDetectorOV>(p, device));
            weights.push_back(w);
        }
        num_kpts = detectors[0]->num_kpts;
    }

    struct Vote { float x, y, c, mw; };

    KptMap fuse_frame(const std::unordered_map<int, std::vector<Vote>>& per_kpt, size_t w, size_t h) const {
        float px_scale = static_cast<float>(std::max(w, h)) / 1920.0f;
        float agree_thresh = std::max(12.0f, 22.0f * px_scale);
        size_t n_models = detectors.size();
        size_t min_votes = n_models >= 3 ? 2 : 1;
        KptMap fused;

        for (const auto& [kid, votes] : per_kpt) {
            float max_c = 0.0f;
            for (const auto& v : votes) max_c = std::max(max_c, v.c);
            if (votes.size() < min_votes && max_c < 0.72f) continue;

            std::vector<Vote> active = votes;
            if (votes.size() >= 3) {
                std::vector<float> xs, ys;
                xs.reserve(votes.size());
                ys.reserve(votes.size());
                for (const auto& v : votes) { xs.push_back(v.x); ys.push_back(v.y); }
                std::sort(xs.begin(), xs.end());
                std::sort(ys.begin(), ys.end());
                float med_x = xs[xs.size() / 2];
                float med_y = ys[ys.size() / 2];

                std::vector<Vote> inl;
                for (const auto& v : votes) {
                    if (std::hypot(v.x - med_x, v.y - med_y) <= agree_thresh) inl.push_back(v);
                }
                if (inl.size() >= 2) {
                    active = std::move(inl);
                } else {
                    std::vector<std::pair<float, Vote>> wd;
                    for (const auto& v : votes) wd.emplace_back(std::hypot(v.x - med_x, v.y - med_y), v);
                    std::sort(wd.begin(), wd.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                    size_t take_n = std::max<size_t>(2, (votes.size() + 1) / 2);
                    active.clear();
                    for (size_t i = 0; i < std::min(take_n, wd.size()); ++i) active.push_back(wd[i].second);
                }
            }
            float w_sum = 0, fx_sum = 0, fy_sum = 0, cm_sum = 0, mw_sum = 0;
            for (const auto& v : active) {
                float wt = v.mw * v.c;
                w_sum += wt;
                fx_sum += v.x * wt;
                fy_sum += v.y * wt;
                cm_sum += v.c * v.mw;
                mw_sum += v.mw;
            }
            if (w_sum <= 1e-6f) continue;
            float avg_c = cm_sum / std::max(1e-6f, mw_sum);
            float vote_ratio = std::min(1.0f, static_cast<float>(active.size()) / std::max(1.0f, static_cast<float>(n_models) * 0.6f));
            float final_c = std::min(0.99f, avg_c * (0.85f + 0.15f * vote_ratio));
            fused.emplace(kid, KptVal{fx_sum / w_sum, fy_sum / w_sum, final_c});
        }
        return fused;
    }

    std::vector<KptMap> fuse_all_frames(
        const std::vector<std::shared_ptr<std::unordered_map<size_t, KptMap>>>& model_outputs,
        size_t n_frames,
        size_t w,
        size_t h) const {
        std::vector<KptMap> out(n_frames);
        for (size_t f = 0; f < n_frames; ++f) {
            std::unordered_map<int, std::vector<Vote>> per_kpt;
            for (size_t m = 0; m < model_outputs.size(); ++m) {
                auto it = model_outputs[m]->find(f);
                if (it == model_outputs[m]->end()) continue;
                for (const auto& [kid, kv] : it->second) {
                    per_kpt[kid].push_back({kv.x, kv.y, kv.conf, weights[m]});
                }
            }
            out[f] = fuse_frame(per_kpt, w, h);
        }
        return out;
    }
};

} // namespace pv
