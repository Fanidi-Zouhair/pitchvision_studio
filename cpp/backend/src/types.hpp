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

struct InferStats {
    std::mutex mu;
    std::vector<std::pair<size_t, Clock::time_point>> submit;
    std::vector<std::pair<size_t, Clock::time_point>> done;
};

} // namespace pv
