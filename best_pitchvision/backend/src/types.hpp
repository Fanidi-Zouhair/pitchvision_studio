#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pv {

using Clock = std::chrono::steady_clock;

struct KptVal {
    float x;
    float y;
    float conf;
};

using KptMap = std::unordered_map<int, KptVal>;
using RawBox = std::array<double, 5>; // [nx1, ny1, nx2, ny2, conf]

struct TaggedBox {
    RawBox b;
    const char* team = "P";
};

struct KptImgEntry {
    int id;
    double nx;
    double ny;
    double conf;
    int ok;
};

struct PlayerImgEntry {
    double nx1, ny1, nx2, ny2, conf;
    std::string team;
};

struct Player2D {
    int id;
    double x;
    double y;
    std::string team;
    double conf;
};

struct FrameEntry {
    size_t frame = 0;
    double t = 0.0;
    std::string radar_status = "N/A";
    size_t inliers = 0;
    double reproj_px = 0.0;
    std::vector<KptImgEntry> kpts_img;
    std::vector<std::array<double, 3>> kpts_2d;
    std::vector<std::array<double, 2>> fov;
    std::vector<std::vector<std::array<double, 2>>> wireframe;
    std::vector<PlayerImgEntry> players_img;
    std::vector<Player2D> players;
};

struct DecodeTimings {
    double total_sec = 0.0;
    double ms_per_frame = 0.0;
    double fps = 0.0;
};

struct ModelStageTimings {
    size_t frames = 0;
    double latency_ms = 0.0;
    double ms_per_frame = 0.0;
    double fps = 0.0;
    double span_sec = 0.0;
};

struct PipelineTimings {
    double stage1_sec = 0.0;
    DecodeTimings decode;
    ModelStageTimings keypoints;
    ModelStageTimings players;
    double post_sec = 0.0;
    double post_ms_per_frame = 0.0;
    double total_sec = 0.0;
    double total_ms_per_frame = 0.0;
};

struct AnalysisResult {
    std::string video;
    std::string schema;
    bool has_player_model = false;
    std::string player_model;
    size_t width = 0;
    size_t height = 0;
    double fps = 30.0;
    size_t total_frames = 0;
    double elapsed_sec = 0.0;
    double avg_fps = 0.0;
    PipelineTimings timings;
    std::vector<FrameEntry> timeline;
};

struct LabFeat {
    bool valid = false;
    std::array<float, 3> lab{0.0f, 0.0f, 0.0f};
};

struct ProgressSnapshot {
    bool active = false;
    std::string stage = "idle";
    std::string filename;
    std::string model_id;
    std::string kp_mode = "balanced";
    size_t current_frame = 0;
    size_t total_frames = 0;
    double pct = 0.0;
    double elapsed_sec = 0.0;
    double eta_sec = 0.0;
    double fps = 0.0;
};

struct ProgressTracker {
    std::mutex mu;
    ProgressSnapshot snap;
    Clock::time_point t_start = Clock::now();

    void start(const std::string& fn, const std::string& mid, const std::string& mode, size_t total = 0) {
        std::lock_guard<std::mutex> lk(mu);
        t_start = Clock::now();
        snap.active = true;
        snap.stage = "loading";
        snap.filename = fn;
        snap.model_id = mid;
        snap.kp_mode = mode;
        snap.current_frame = 0;
        snap.total_frames = total;
        snap.pct = 0.0;
        snap.elapsed_sec = 0.0;
        snap.eta_sec = 0.0;
        snap.fps = 0.0;
    }

    void update_stage(const std::string& st, size_t cur_f, size_t tot_f, double pct_override = -1.0) {
        std::lock_guard<std::mutex> lk(mu);
        double el = std::chrono::duration<double>(Clock::now() - t_start).count();
        snap.stage = st;
        snap.current_frame = cur_f;
        if (tot_f > 0) snap.total_frames = tot_f;
        snap.elapsed_sec = el;
        snap.fps = (el > 0.05 && cur_f > 0) ? (static_cast<double>(cur_f) / el) : 0.0;
        if (pct_override >= 0.0) {
            snap.pct = pct_override;
        } else if (snap.total_frames > 0) {
            double frac = std::min(1.0, static_cast<double>(cur_f) / static_cast<double>(snap.total_frames));
            snap.pct = frac * 90.0;
        }
        if (snap.stage == "inference" && snap.total_frames > cur_f && snap.fps > 0.5) {
            snap.eta_sec = static_cast<double>(snap.total_frames - cur_f) / snap.fps;
        } else if (snap.stage == "post") {
            snap.eta_sec = std::max(0.5, el * 0.05);
        } else {
            snap.eta_sec = 0.0;
        }
    }

    void finish(bool ok) {
        std::lock_guard<std::mutex> lk(mu);
        snap.elapsed_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
        snap.stage = ok ? "done" : "error";
        snap.pct = ok ? 100.0 : snap.pct;
        snap.eta_sec = 0.0;
        snap.active = false;
    }

    ProgressSnapshot read() {
        std::lock_guard<std::mutex> lk(mu);
        if (snap.active) {
            snap.elapsed_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
        }
        return snap;
    }
};

struct InferStats {
    std::mutex mu;
    std::vector<std::pair<size_t, Clock::time_point>> submit;
    std::vector<std::pair<size_t, Clock::time_point>> done;
};

} // namespace pv
