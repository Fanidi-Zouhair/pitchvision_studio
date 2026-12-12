#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <windows.h>

namespace fs = std::filesystem;

namespace pv {

inline constexpr const char* OV_DEVICE = "GPU";
inline constexpr float CONF_THRESHOLD = 0.35f;
inline constexpr float PITCH_L = 105.0f;
inline constexpr float PITCH_W = 68.0f;
inline constexpr const char* DEFAULT_VIDEO_PATH = R"(C:\Users\hp\Videos\Video Project 2.mp4)";

inline std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), len);
    return w;
}

inline std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return {};
    std::string s(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), len, nullptr, nullptr);
    return s;
}

inline std::string path_to_utf8(const fs::path& p) {
    return wide_to_utf8(p.wstring());
}

inline fs::path utf8_to_path(const std::string& s) {
    return fs::path(utf8_to_wide(s));
}

inline std::string url_encode(const std::string& s) {
    static constexpr char hex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 3);
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(hex[(c >> 4) & 0xF]);
            out.push_back(hex[c & 0xF]);
        }
    }
    return out;
}

inline std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

inline bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

inline bool is_video_ext(const std::string& name) {
    auto low = to_lower_ascii(name);
    static constexpr const char* exts[] = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"};
    for (auto* e : exts) {
        if (ends_with(low, e)) return true;
    }
    return false;
}

inline double round_n(double v, int decimals) {
    double f = std::pow(10.0, decimals);
    return std::round(v * f) / f;
}

inline fs::path resolve_fused_xml(const fs::path& xml_path) {
    auto s = path_to_utf8(xml_path);
    if (ends_with(s, "_fp16.xml") && !ends_with(s, "_fused_fp16.xml")) {
        fs::path fused = utf8_to_path(s.substr(0, s.size() - 9) + "_fused_fp16.xml");
        fs::path bin = fused;
        bin.replace_extension(".bin");
        std::error_code ec;
        if (fs::exists(fused, ec) && fs::exists(bin, ec)) {
            return fused;
        }
    }
    return xml_path;
}

struct AppPaths {
    fs::path workspace_root;
    fs::path models_dir;
    fs::path ov_cache_dir;
    fs::path uploads_dir;
    fs::path outputs_dir;
    fs::path dataset_images_dir;
    fs::path dataset_labels_dir;
    fs::path dataset_preview_dir;
    fs::path dataset_pc2_images_dir;
    fs::path dataset_pc2_labels_dir;
    fs::path dataset_pc2_preview_dir;
    fs::path dataset_hub2_images_dir;
    fs::path dataset_hub2_labels_dir;
    fs::path dataset_hub2_preview_dir;
    fs::path benchmark_gt_images_dir;
    fs::path benchmark_gt_labels_dir;
    fs::path benchmark_gt_preview_dir;
    fs::path user_videos_dir;
    fs::path user_downloads_dir;

    static fs::path find_workspace_root() {
        std::error_code ec;
        if (const char* env_root = std::getenv("PITCHVISION_ROOT")) {
            fs::path p(env_root);
            if (fs::exists(p / "backend" / "models", ec)) return p;
        }
        fs::path cur = fs::current_path(ec);
        for (int i = 0; i < 6; ++i) {
            if (fs::exists(cur / "backend" / "models", ec)) return cur;
            if (!cur.has_parent_path() || cur == cur.parent_path()) break;
            cur = cur.parent_path();
        }
        wchar_t buf[MAX_PATH];
        if (GetModuleFileNameW(nullptr, buf, MAX_PATH) > 0) {
            cur = fs::path(buf);
            for (int i = 0; i < 6; ++i) {
                if (fs::exists(cur / "backend" / "models", ec)) return cur;
                if (!cur.has_parent_path() || cur == cur.parent_path()) break;
                cur = cur.parent_path();
            }
        }
        return fs::path(R"(C:\Users\hp\Documents\pitchvision-studio)");
    }

    static const AppPaths& instance() {
        static AppPaths p = [] {
            AppPaths a;
            a.workspace_root = find_workspace_root();
            auto backend = a.workspace_root / "backend";
            a.models_dir = backend / "models";
            a.ov_cache_dir = a.models_dir / ".ov_cache";
            a.uploads_dir = backend / "uploads";
            a.outputs_dir = backend / "outputs";

            auto hub = a.workspace_root / "dataset_hub" / "data";
            auto pc2 = a.workspace_root / "dataset_hub" / "dataPc2";
            auto hub2 = a.workspace_root / "dataset_hub2";
            auto bgt = a.workspace_root / "benchmark_suite" / "frames_gt";

            a.dataset_images_dir = hub / "images";
            a.dataset_labels_dir = hub / "labels";
            a.dataset_preview_dir = hub / "preview";
            a.dataset_pc2_images_dir = pc2 / "images";
            a.dataset_pc2_labels_dir = pc2 / "labels";
            a.dataset_pc2_preview_dir = pc2 / "preview";
            a.dataset_hub2_images_dir = hub2 / "images";
            a.dataset_hub2_labels_dir = hub2 / "labels";
            a.dataset_hub2_preview_dir = hub2 / "preview";
            a.benchmark_gt_images_dir = bgt / "images";
            a.benchmark_gt_labels_dir = bgt / "labels";
            a.benchmark_gt_preview_dir = bgt / "preview";

            const char* home = std::getenv("USERPROFILE");
            fs::path hp = home ? fs::path(home) : fs::path(R"(C:\Users\hp)");
            a.user_videos_dir = hp / "Videos";
            a.user_downloads_dir = hp / "Downloads";

            std::error_code ec;
            for (const auto* d : {
                     &a.models_dir, &a.ov_cache_dir, &a.uploads_dir, &a.outputs_dir,
                     &a.dataset_images_dir, &a.dataset_labels_dir, &a.dataset_preview_dir,
                     &a.dataset_pc2_images_dir, &a.dataset_pc2_labels_dir, &a.dataset_pc2_preview_dir,
                     &a.dataset_hub2_images_dir, &a.dataset_hub2_labels_dir, &a.dataset_hub2_preview_dir,
                     &a.benchmark_gt_images_dir, &a.benchmark_gt_labels_dir, &a.benchmark_gt_preview_dir,
                 }) {
                fs::create_directories(*d, ec);
            }
            return a;
        }();
        return p;
    }
};

struct DatasetDirs {
    const fs::path* images;
    const fs::path* labels;
    const fs::path* preview;
    const char* url_prefix;
};

inline DatasetDirs get_dataset_paths(const std::string& source) {
    const auto& P = AppPaths::instance();
    auto s = to_lower_ascii(source);
    if (s == "benchmark" || s == "bench" || s == "frames_gt") {
        return {&P.benchmark_gt_images_dir, &P.benchmark_gt_labels_dir, &P.benchmark_gt_preview_dir, "/benchmark_gt_images"};
    }
    if (s == "hub2" || s == "data2" || s == "dataset_hub2") {
        return {&P.dataset_hub2_images_dir, &P.dataset_hub2_labels_dir, &P.dataset_hub2_preview_dir, "/dataset_hub2_images"};
    }
    if (s == "pc2" || s == "datapc2") {
        return {&P.dataset_pc2_images_dir, &P.dataset_pc2_labels_dir, &P.dataset_pc2_preview_dir, "/dataset_pc2_images"};
    }
    return {&P.dataset_images_dir, &P.dataset_labels_dir, &P.dataset_preview_dir, "/dataset_images"};
}

struct ModelEntry {
    const char* id;
    const char* label;
    bool is_ensemble;
    const char* single_file;
    std::vector<std::pair<const char*, float>> ensemble;
};

struct PlayerModelEntry {
    const char* id;
    const char* label;
    std::vector<const char*> files;
};

inline const std::vector<ModelEntry>& model_registry() {
    static const std::vector<ModelEntry> reg = {
        {"ensemble_F", "🔥 Ensemble F (F1+F2+F3) — Consensus Famille F (5K • Anti-Jitter)", true, "",
         {{"model_F3_fp16.xml", 1.5f}, {"model_F2_fp16.xml", 1.3f}, {"model_F1_fp16.xml", 1.0f}}},
        {"model_F1_int8", "⚡ Model F1 INT8 — RepViT-M0.9 + FPN + SafeGAU (NNCF INT8 • Ultra-Fast)", false, "model_F1_fused_int8.xml", {}},
        {"model_F1", "🆕 Model F1 — RepViT-M0.9 + FPN + SafeGAU (5K • 512×288)", false, "model_F1_fp16.xml", {}},
        {"model_F2", "🆕 Model F2 — RepViT-M1.5 + FPN + SafeGAU (5K • 512×288)", false, "model_F2_fp16.xml", {}},
        {"model_F3", "🆕 Model F3 — ConvNeXt-Tiny + FPN + SafeGAU (5K • 512×288)", false, "model_F3_fp16.xml", {}},
        {"ensemble_ABCDE", "🔥 Ensemble (A+B+C+D+E) — Consensus 5 Modèles (Anti-Jitter Max)", true, "",
         {{"model_E_fp16.xml", 1.8f}, {"model_D_fp16.xml", 1.3f}, {"model_A_fp16.xml", 1.0f},
          {"model_B_fp16.xml", 1.0f}, {"model_C_fp16.xml", 1.0f}}},
        {"ensemble_EDA", "⚡ Ensemble Rapide (E+D+A) — 3 Architectures (RepViT+SimCC+ResNet)", true, "",
         {{"model_E_fp16.xml", 1.8f}, {"model_D_fp16.xml", 1.2f}, {"model_A_fp16.xml", 1.0f}}},
        {"model_E", "Model E — V2 Master RepViT-M0.9 + FPN + SafeGAU (512×288)", false, "model_E_fp16.xml", {}},
        {"model_D", "Model D — SimCC 1D (3.7M • Ultra-Fast)", false, "model_D_fp16.xml", {}},
        {"model_A", "Model A — ResNet34 Pure Vision (23.7M)", false, "model_A_fp16.xml", {}},
        {"model_B", "Model B — ResNet34 Mask + Soft Math (23.7M)", false, "model_B_fp16.xml", {}},
        {"model_C", "Model C — ResNet34 Heatmap + Heavy Math (23.7M)", false, "model_C_fp16.xml", {}},
        {"legacy_39", "Legacy — Pro 320 (Old 39-pt Model)", false, "best_pose_pro_320_fp16.xml", {}},
    };
    return reg;
}

inline const std::vector<PlayerModelEntry>& player_model_registry() {
    static const std::vector<PlayerModelEntry> reg = {
        {"pvdet_A1_int8", "🚀 PVDet-A1 INT8 (RepViT-M0.9 • 960×544 • NNCF INT8)", {"pvdet_A1_fused_int8.xml"}},
        {"pvdet_A2", "⚽ PVDet-A2 (RepViT-M1.5 • 960×544)", {"pvdet_A2_fused_fp16.xml", "pvdet_A2_fp16.xml"}},
        {"pvdet_A1", "⚡ PVDet-A1 (RepViT-M0.9 • 960×544)", {"pvdet_A1_fused_fp16.xml", "pvdet_A1_fp16.xml"}},
        {"pvdet_A3", "🎯 PVDet-A3 (ConvNeXt-Tiny • 960×544)", {"pvdet_A3_fused_fp16.xml", "pvdet_A3_fp16.xml"}},
    };
    return reg;
}

inline const ModelEntry* find_model_entry(const std::string& id) {
    for (const auto& m : model_registry()) {
        if (id == m.id) return &m;
    }
    return nullptr;
}

inline const PlayerModelEntry* find_player_model_entry(const std::string& id) {
    for (const auto& m : player_model_registry()) {
        if (id == m.id) return &m;
    }
    return nullptr;
}

inline const std::unordered_map<int, int>& native33_to_legacy39() {
    static const std::unordered_map<int, int> m = {
        {1, 17}, {2, 16}, {3, 31}, {4, 35}, {5, 11}, {6, 10}, {7, 12}, {8, 15}, {9, 36}, {10, 37},
        {27, 32}, {28, 34}, {31, 33},
        {11, 18}, {12, 19}, {13, 21}, {14, 22}, {15, 20}, {16, 9}, {33, 39},
        {22, 1}, {21, 2}, {20, 23}, {19, 27}, {18, 7}, {17, 8}, {24, 3}, {23, 28}, {26, 6}, {25, 29},
        {30, 24}, {29, 26}, {32, 25},
    };
    return m;
}

} // namespace pv
