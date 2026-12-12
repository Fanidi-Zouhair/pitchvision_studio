#include "config.hpp"
#include "dataset.hpp"
#include "httplib.h"
#include "json.hpp"
#include "metrics.hpp"
#include "pipeline.hpp"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace pv;
using json = nlohmann::json;

namespace {

struct AppState {
    std::mutex mu;
    std::deque<std::string> order;
    std::unordered_map<std::string, std::shared_ptr<MatchAnalysisPipeline>> cache;
    ProgressTracker progress;

    static fs::path resolve_player_xml(const std::string& pid) {
        std::error_code ec;
        auto s = to_lower_ascii(pid);
        if (s == "none") return {};
        if (const auto* entry = find_player_model_entry(pid)) {
            for (const char* f : entry->files) {
                fs::path p = AppPaths::instance().models_dir / f;
                if (fs::exists(p, ec)) return p;
            }
            return {};
        }
        for (const auto& entry : player_model_registry()) {
            for (const char* f : entry.files) {
                fs::path p = AppPaths::instance().models_dir / f;
                if (fs::exists(p, ec)) return p;
            }
        }
        return {};
    }

    std::shared_ptr<MatchAnalysisPipeline> get_pipeline(const std::string& model_id, const std::string& player_model_id) {
        const auto* meta = find_model_entry(model_id);
        if (!meta) throw std::runtime_error("Model ID unknown: " + model_id);
        fs::path pxml = resolve_player_xml(player_model_id);

        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(model_id);
        if (it != cache.end()) {
            it->second->set_player_detector(pxml, OV_DEVICE);
            return it->second;
        }
        while (cache.size() >= 2 && !order.empty()) {
            cache.erase(order.front());
            order.pop_front();
        }
        std::shared_ptr<MatchAnalysisPipeline> pipe;
        std::error_code ec;
        if (meta->is_ensemble) {
            std::vector<std::pair<fs::path, float>> present;
            for (const auto& [fn, w] : meta->ensemble) {
                fs::path p = AppPaths::instance().models_dir / fn;
                if (fs::exists(p, ec)) present.emplace_back(p, w);
            }
            if (present.size() < 2) throw std::runtime_error("Not enough models found for " + model_id);
            pipe = MatchAnalysisPipeline::make_ensemble(present, OV_DEVICE, pxml);
        } else {
            fs::path p = AppPaths::instance().models_dir / meta->single_file;
            if (!fs::exists(p, ec)) throw std::runtime_error("Model file not found: " + path_to_utf8(p));
            pipe = MatchAnalysisPipeline::make_single(p, OV_DEVICE, pxml);
        }
        order.push_back(model_id);
        cache[model_id] = pipe;
        return pipe;
    }
};

json get_available_models() {
    json arr = json::array();
    std::error_code ec;
    const auto& mdir = AppPaths::instance().models_dir;
    for (const auto& m : model_registry()) {
        if (m.is_ensemble) {
            size_t cnt = 0;
            for (const auto& [fn, w] : m.ensemble) {
                (void)w;
                if (fs::exists(mdir / fn, ec)) ++cnt;
            }
            if (cnt >= 2) arr.push_back({{"id", m.id}, {"label", m.label}, {"file", std::to_string(cnt) + " models"}});
        } else {
            if (fs::exists(mdir / m.single_file, ec)) arr.push_back({{"id", m.id}, {"label", m.label}, {"file", m.single_file}});
        }
    }
    return arr;
}

json get_available_player_models() {
    json arr = json::array();
    std::error_code ec;
    const auto& mdir = AppPaths::instance().models_dir;
    for (const auto& m : player_model_registry()) {
        for (const char* fn : m.files) {
            if (fs::exists(mdir / fn, ec)) {
                arr.push_back({{"id", m.id}, {"label", m.label}, {"file", fn}});
                break;
            }
        }
    }
    return arr;
}

std::string ensure_default_video() {
    std::error_code ec;
    fs::path def_p = utf8_to_path(DEFAULT_VIDEO_PATH);
    if (fs::exists(def_p, ec)) {
        std::string fn = path_to_utf8(def_p.filename());
        fs::path dst = AppPaths::instance().uploads_dir / utf8_to_path(fn);
        if (!fs::exists(dst, ec)) fs::copy_file(def_p, dst, ec);
        return fn;
    }
    std::vector<std::pair<fs::file_time_type, std::string>> vids;
    for (const auto& e : fs::directory_iterator(AppPaths::instance().uploads_dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        std::string n = path_to_utf8(e.path().filename());
        if (!ends_with(n, "_web.mp4") && is_video_ext(n)) {
            vids.emplace_back(e.last_write_time(ec), std::move(n));
        }
    }
    if (vids.empty()) return {};
    std::sort(vids.begin(), vids.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    return vids.front().second;
}

json list_available_videos() {
    const auto& P = AppPaths::instance();
    std::error_code ec;
    std::unordered_set<std::string> seen;
    struct VItem { fs::file_time_type mt; json j; };
    std::vector<VItem> items;
    struct Src { const char* label; const fs::path* dir; };
    const Src srcs[] = {{"uploads", &P.uploads_dir}, {"Videos", &P.user_videos_dir}, {"Downloads", &P.user_downloads_dir}};
    for (const auto& s : srcs) {
        if (!fs::exists(*s.dir, ec)) continue;
        for (const auto& e : fs::directory_iterator(*s.dir, ec)) {
            if (!e.is_regular_file(ec)) continue;
            std::string fn = path_to_utf8(e.path().filename());
            if (ends_with(fn, "_web.mp4") || !is_video_ext(fn) || seen.count(fn)) continue;
            seen.insert(fn);
            double mb = round_n(static_cast<double>(e.file_size(ec)) / (1024.0 * 1024.0), 1);
            items.push_back({e.last_write_time(ec), {{"filename", fn}, {"size_mb", mb}, {"source", s.label}}});
        }
    }
    std::sort(items.begin(), items.end(), [](const VItem& a, const VItem& b) { return a.mt > b.mt; });
    json arr = json::array();
    for (auto& it : items) arr.push_back(std::move(it.j));
    return arr;
}

fs::path stage_video_to_uploads(const std::string& filename) {
    const auto& P = AppPaths::instance();
    std::error_code ec;
    fs::path dst = P.uploads_dir / utf8_to_path(filename);
    if (fs::exists(dst, ec)) return dst;
    for (const auto* d : {&P.user_videos_dir, &P.user_downloads_dir}) {
        fs::path src = *d / utf8_to_path(filename);
        if (fs::is_regular_file(src, ec)) {
            fs::copy_file(src, dst, ec);
            return dst;
        }
    }
    throw std::runtime_error("Video not found: " + filename);
}

std::string ensure_browser_playable(const std::string& fname) {
    auto low = to_lower_ascii(fname);
    if (ends_with(low, ".mp4") || ends_with(low, ".webm")) return fname;
    return fname;
}

fs::path gt_file_path(const std::string& filename) {
    std::string stem = path_to_utf8(utf8_to_path(filename).stem());
    return AppPaths::instance().outputs_dir / utf8_to_path(stem + "_user_gt.json");
}

json load_user_gt(const std::string& filename) {
    fs::path p = gt_file_path(filename);
    std::error_code ec;
    if (!fs::exists(p, ec)) return {{"video", filename}, {"frames", json::object()}};
    try {
        std::ifstream ifs(p);
        json j;
        ifs >> j;
        if (!j.contains("frames")) j["frames"] = json::object();
        return j;
    } catch (...) {
        return {{"video", filename}, {"frames", json::object()}};
    }
}

json timings_to_json(const PipelineTimings& tm) {
    return {
        {"stage1_sec", tm.stage1_sec},
        {"decode", {{"total_sec", tm.decode.total_sec}, {"ms_per_frame", tm.decode.ms_per_frame}, {"fps", tm.decode.fps}}},
        {"keypoints", {{"frames", tm.keypoints.frames}, {"latency_ms", tm.keypoints.latency_ms},
                       {"ms_per_frame", tm.keypoints.ms_per_frame}, {"fps", tm.keypoints.fps}, {"span_sec", tm.keypoints.span_sec}}},
        {"players", {{"frames", tm.players.frames}, {"latency_ms", tm.players.latency_ms},
                     {"ms_per_frame", tm.players.ms_per_frame}, {"fps", tm.players.fps}, {"span_sec", tm.players.span_sec}}},
        {"post_sec", tm.post_sec},
        {"post_ms_per_frame", tm.post_ms_per_frame},
        {"total_sec", tm.total_sec},
        {"total_ms_per_frame", tm.total_ms_per_frame},
    };
}

json run_analysis_resp(AppState& state, const std::string& filename, const std::string& model_id,
                       const std::string& player_model_id, const std::string& kp_mode = "balanced",
                       AnalysisResult* out_obj = nullptr) {
    auto avail = get_available_models();
    if (avail.empty()) throw std::runtime_error("No OpenVINO models found!");
    std::string chosen = avail[0]["id"].get<std::string>();
    for (const auto& m : avail) if (m["id"].get<std::string>() == model_id) { chosen = model_id; break; }

    std::string mode = to_lower_ascii(kp_mode);
    if (mode != "precision" && mode != "turbo") mode = "balanced";

    state.progress.start(filename, chosen, mode, 0);
    try {
        fs::path video_path = stage_video_to_uploads(filename);
        std::string playable = ensure_browser_playable(filename);
        std::string stem = path_to_utf8(utf8_to_path(filename).stem());
        std::string out_name = stem + "_" + chosen + "_analysis.json";
        fs::path out_json = AppPaths::instance().outputs_dir / utf8_to_path(out_name);

        auto pipe = state.get_pipeline(chosen, player_model_id);
        AnalysisResult result = pipe->analyze_video(video_path, out_json, mode, &state.progress);

        json summary = compute_match_summary(result.timeline);
        double jitter = compute_temporal_jitter_px(result.timeline, 320.0);
        const auto* meta = find_model_entry(chosen);
        json resp = {
            {"model_id", chosen},
            {"model_label", meta ? meta->label : chosen.c_str()},
            {"player_model", result.has_player_model ? json(result.player_model) : json(nullptr)},
            {"kp_mode", mode},
            {"timings", timings_to_json(result.timings)},
            {"schema", result.schema},
            {"filename", filename},
            {"video_url", "http://127.0.0.1:8000/uploads/" + url_encode(playable)},
            {"analysis_url", "http://127.0.0.1:8000/outputs/" + url_encode(out_name)},
            {"elapsed_sec", result.elapsed_sec},
            {"avg_fps", result.avg_fps},
            {"ms_per_frame", round_n(1000.0 / std::max(0.1, result.avg_fps), 1)},
            {"jitter_px", jitter},
            {"summary", summary},
        };
        state.progress.finish(true);
        if (out_obj) *out_obj = std::move(result);
        return resp;
    } catch (...) {
        state.progress.finish(false);
        throw;
    }
}

void add_cors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "*");
}

void send_json(httplib::Response& res, const json& j, int status = 200) {
    add_cors(res);
    res.status = status;
    res.set_content(j.dump(), "application/json");
}

std::string get_param(const httplib::Request& req, const char* key, const std::string& def = "") {
    if (req.has_param(key)) return req.get_param_value(key);
    return def;
}

} // namespace

int main() {
    const auto& P = AppPaths::instance();
    AppState state;
    httplib::Server svr;
    svr.set_payload_max_length(1024ULL * 1024ULL * 1024ULL * 2ULL);

    svr.set_post_routing_handler([](const httplib::Request&, httplib::Response& res) {
        if (!res.has_header("Access-Control-Allow-Origin")) {
            add_cors(res);
        }
    });

    svr.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
        add_cors(res);
        res.status = 204;
    });

    svr.set_mount_point("/uploads", path_to_utf8(P.uploads_dir));
    svr.set_mount_point("/outputs", path_to_utf8(P.outputs_dir));
    svr.set_mount_point("/dataset_images", path_to_utf8(P.dataset_images_dir));
    svr.set_mount_point("/dataset_pc2_images", path_to_utf8(P.dataset_pc2_images_dir));
    svr.set_mount_point("/dataset_hub2_images", path_to_utf8(P.dataset_hub2_images_dir));
    svr.set_mount_point("/benchmark_gt_images", path_to_utf8(P.benchmark_gt_images_dir));

    svr.Get("/api/health", [](const httplib::Request&, httplib::Response& res) {
        send_json(res, {
            {"status", "ok"},
            {"backend", "best-hybrid-cpp20-simd"},
            {"device", OV_DEVICE},
            {"models", get_available_models()},
            {"player_models", get_available_player_models()},
        });
    });

    svr.Get("/api/progress", [&state](const httplib::Request&, httplib::Response& res) {
        auto s = state.progress.read();
        send_json(res, {
            {"active", s.active},
            {"stage", s.stage},
            {"filename", s.filename},
            {"model_id", s.model_id},
            {"kp_mode", s.kp_mode},
            {"current_frame", s.current_frame},
            {"total_frames", s.total_frames},
            {"pct", round_n(s.pct, 1)},
            {"elapsed_sec", round_n(s.elapsed_sec, 1)},
            {"eta_sec", round_n(s.eta_sec, 1)},
            {"fps", round_n(s.fps, 1)},
        });
    });

    svr.Get("/api/models", [](const httplib::Request&, httplib::Response& res) {
        std::string def = ensure_default_video();
        std::string play = def.empty() ? "" : ensure_browser_playable(def);
        send_json(res, {
            {"models", get_available_models()},
            {"player_models", get_available_player_models()},
            {"videos", list_available_videos()},
            {"default_video", {
                {"filename", def.empty() ? json(nullptr) : json(def)},
                {"video_url", play.empty() ? json(nullptr) : json("http://127.0.0.1:8000/uploads/" + url_encode(play))},
            }},
        });
    });

    svr.Post("/api/select-video", [](const httplib::Request& req, httplib::Response& res) {
        try {
            std::string fn = get_param(req, "filename");
            stage_video_to_uploads(fn);
            std::string play = ensure_browser_playable(fn);
            send_json(res, {{"filename", fn}, {"video_url", "http://127.0.0.1:8000/uploads/" + url_encode(play)}});
        } catch (const std::exception& e) {
            send_json(res, {{"detail", e.what()}}, 404);
        }
    });

    svr.Post("/api/analyze", [&state](const httplib::Request& req, httplib::Response& res) {
        try {
            if (!req.form.has_file("file")) {
                send_json(res, {{"detail", "No file uploaded"}}, 400);
                return;
            }
            const auto& f = req.form.get_file("file");
            std::string fn = f.filename.empty() ? "upload.mp4" : f.filename;
            fs::path dst = AppPaths::instance().uploads_dir / utf8_to_path(fn);
            {
                std::ofstream ofs(dst, std::ios::binary);
                ofs.write(f.content.data(), static_cast<std::streamsize>(f.content.size()));
            }
            std::string mid = get_param(req, "model_id", "model_D");
            std::string pmid = get_param(req, "player_model_id", "auto");
            std::string kp_mode = get_param(req, "kp_mode", "balanced");
            send_json(res, run_analysis_resp(state, fn, mid, pmid, kp_mode));
        } catch (const std::exception& e) {
            send_json(res, {{"detail", e.what()}}, 500);
        }
    });

    svr.Post("/api/analyze-existing", [&state](const httplib::Request& req, httplib::Response& res) {
        try {
            ensure_default_video();
            std::string fn = get_param(req, "filename");
            std::string mid = get_param(req, "model_id", "model_D");
            std::string pmid = get_param(req, "player_model_id", "auto");
            std::string kp_mode = get_param(req, "kp_mode", "balanced");
            send_json(res, run_analysis_resp(state, fn, mid, pmid, kp_mode));
        } catch (const std::exception& e) {
            send_json(res, {{"detail", e.what()}}, 500);
        }
    });

    svr.Get("/api/gt", [](const httplib::Request& req, httplib::Response& res) {
        send_json(res, load_user_gt(get_param(req, "filename")));
    });

    svr.Post("/api/gt", [](const httplib::Request& req, httplib::Response& res) {
        try {
            std::string fn = get_param(req, "filename");
            json payload = json::parse(req.body);
            json frames = payload.contains("frames") ? payload["frames"] : json::object();
            size_t fc = 0;
            if (frames.is_object()) {
                for (const auto& [k, v] : frames.items()) {
                    if (v.is_object() && !v.empty()) ++fc;
                }
            }
            fs::path p = gt_file_path(fn);
            json data = {{"video", fn}, {"frames", frames}};
            std::ofstream ofs(p);
            ofs << data.dump(2);
            send_json(res, {{"status", "saved"}, {"path", path_to_utf8(p)}, {"frames_count", fc}});
        } catch (const std::exception& e) {
            send_json(res, {{"detail", e.what()}}, 500);
        }
    });

    svr.Post("/api/benchmark-all", [&state](const httplib::Request& req, httplib::Response& res) {
        try {
            ensure_default_video();
            std::string fn = get_param(req, "filename");
            auto avail = get_available_models();
            json user_gt = load_user_gt(fn);
            json rows = json::array();
            for (const auto& m : avail) {
                std::string mid = m["id"].get<std::string>();
                AnalysisResult robj;
                json r = run_analysis_resp(state, fn, mid, "auto", "balanced", &robj);
                json gm = evaluate_timeline_against_gt(robj, user_gt, 320.0);
                json row = {
                    {"model_id", r["model_id"]}, {"model_label", r["model_label"]}, {"schema", r["schema"]},
                    {"analysis_url", r["analysis_url"]}, {"elapsed_sec", r["elapsed_sec"]},
                    {"avg_fps", r["avg_fps"]}, {"ms_per_frame", r["ms_per_frame"]},
                    {"jitter_px", r["jitter_px"]}, {"radar_ok_pct", r["summary"]["radar_ok_pct"]},
                };
                for (const auto& [k, v] : gm.items()) row[k] = v;
                rows.push_back(std::move(row));
            }
            bool has_gt = false;
            for (const auto& r : rows) if (!r["gt_mean_px"].is_null()) { has_gt = true; break; }
            std::sort(rows.begin(), rows.end(), [has_gt](const json& a, const json& b) {
                if (has_gt) {
                    double ea = a["gt_mean_px"].is_null() ? 999.0 : a["gt_mean_px"].get<double>();
                    double eb = b["gt_mean_px"].is_null() ? 999.0 : b["gt_mean_px"].get<double>();
                    if (ea != eb) return ea < eb;
                    return a["avg_fps"].get<double>() > b["avg_fps"].get<double>();
                }
                double ra = a["radar_ok_pct"].get<double>(), rb = b["radar_ok_pct"].get<double>();
                if (ra != rb) return ra > rb;
                return a["jitter_px"].get<double>() < b["jitter_px"].get<double>();
            });
            send_json(res, {{"filename", fn}, {"has_user_gt", has_gt}, {"leaderboard", rows}});
        } catch (const std::exception& e) {
            send_json(res, {{"detail", e.what()}}, 500);
        }
    });

    svr.Get("/api/dataset/items", [](const httplib::Request& req, httplib::Response& res) {
        size_t page = 1, ps = 50, mink = 0, maxk = 33;
        try { if (req.has_param("page")) page = std::stoull(req.get_param_value("page")); } catch (...) {}
        try { if (req.has_param("page_size")) ps = std::stoull(req.get_param_value("page_size")); } catch (...) {}
        try { if (req.has_param("min_kpts")) mink = std::stoull(req.get_param_value("min_kpts")); } catch (...) {}
        try { if (req.has_param("max_kpts")) maxk = std::stoull(req.get_param_value("max_kpts")); } catch (...) {}
        send_json(res, dataset::list_items(page, ps, mink, maxk, get_param(req, "search"), get_param(req, "source", "pc1")));
    });

    svr.Post("/api/dataset/batch-delete", [](const httplib::Request& req, httplib::Response& res) {
        try {
            send_json(res, dataset::batch_delete(get_param(req, "source", "pc1"), json::parse(req.body)));
        } catch (const std::exception& e) {
            send_json(res, {{"detail", e.what()}}, 400);
        }
    });

    svr.Get(R"(/api/dataset/item/(.+))", [](const httplib::Request& req, httplib::Response& res) {
        bool found = false;
        json j = dataset::get_item(req.matches[1].str(), get_param(req, "source", "pc1"), found);
        if (!found) send_json(res, {{"detail", "Image not found"}}, 404);
        else send_json(res, j);
    });

    svr.Post(R"(/api/dataset/item/(.+))", [](const httplib::Request& req, httplib::Response& res) {
        try {
            send_json(res, dataset::update_item(req.matches[1].str(), get_param(req, "source", "pc1"), json::parse(req.body)));
        } catch (const std::exception& e) {
            send_json(res, {{"detail", e.what()}}, 400);
        }
    });

    svr.Delete(R"(/api/dataset/item/(.+))", [](const httplib::Request& req, httplib::Response& res) {
        bool del = false;
        json j = dataset::delete_item(req.matches[1].str(), get_param(req, "source", "pc1"), del);
        if (!del) send_json(res, {{"detail", "File not found"}}, 404);
        else send_json(res, j);
    });

    // Single-Exe static UI serving: mount built SolidJS frontend/dist at "/"
    {
        std::error_code ec;
        fs::path fe_dist;
        wchar_t exe_buf[MAX_PATH];
        if (GetModuleFileNameW(nullptr, exe_buf, MAX_PATH) > 0) {
            fs::path cand = fs::path(exe_buf).parent_path().parent_path().parent_path() / "frontend" / "dist";
            if (fs::exists(cand / "index.html", ec)) fe_dist = cand;
        }
        if (fe_dist.empty()) {
            fs::path cand = P.workspace_root / "best_pitchvision" / "frontend" / "dist";
            if (fs::exists(cand / "index.html", ec)) fe_dist = cand;
        }
        if (!fe_dist.empty()) {
            svr.set_mount_point("/", path_to_utf8(fe_dist));
            std::fprintf(stderr, "Serving SolidJS UI directly from %s -> http://127.0.0.1:8000\n",
                         path_to_utf8(fe_dist).c_str());
        }
    }

    std::fprintf(stderr, "PitchVision Studio C++20 backend listening on http://127.0.0.1:8000 (workspace: %s)\n",
                 path_to_utf8(P.workspace_root).c_str());
    std::fflush(stderr);
    svr.listen("127.0.0.1", 8000);
    return 0;
}
