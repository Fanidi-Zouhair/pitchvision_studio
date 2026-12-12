#pragma once

#include "config.hpp"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace pv::dataset {

using json = nlohmann::json;

inline size_t count_visible_kpts(const fs::path& lbl_path) {
    std::ifstream ifs(lbl_path);
    if (!ifs) return 0;
    std::vector<std::string> parts;
    std::string tok;
    while (ifs >> tok) parts.push_back(std::move(tok));
    if (parts.size() < 5) return 0;
    size_t cnt = 0;
    for (size_t i = 5; i + 2 < parts.size(); i += 3) {
        try {
            if (static_cast<int>(std::stod(parts[i + 2])) > 0) ++cnt;
        } catch (...) {}
    }
    return cnt;
}

inline json list_items(size_t page, size_t page_size, size_t min_kpts, size_t max_kpts,
                       const std::string& search, const std::string& source) {
    page = std::max<size_t>(1, page);
    page_size = std::clamp<size_t>(page_size, 10, 200);
    auto dirs = get_dataset_paths(source);
    std::error_code ec;
    if (!fs::exists(*dirs.images, ec)) {
        return {{"source", source}, {"total", 0}, {"page", page}, {"page_size", page_size}, {"total_pages", 1}, {"items", json::array()}};
    }

    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(*dirs.images, ec)) {
        if (!e.is_regular_file(ec)) continue;
        std::string name = path_to_utf8(e.path().filename());
        std::string low = to_lower_ascii(name);
        if (ends_with(low, ".jpg") || ends_with(low, ".png") || ends_with(low, ".jpeg")) {
            files.push_back(std::move(name));
        }
    }
    std::sort(files.begin(), files.end());

    std::string q = to_lower_ascii(search);
    while (!q.empty() && q.front() == ' ') q.erase(q.begin());
    while (!q.empty() && q.back() == ' ') q.pop_back();

    json items_all = json::array();
    for (const auto& f : files) {
        if (!q.empty() && to_lower_ascii(f).find(q) == std::string::npos) continue;
        fs::path fp = utf8_to_path(f);
        std::string stem = path_to_utf8(fp.stem());
        size_t kc = count_visible_kpts(*dirs.labels / utf8_to_path(stem + ".txt"));
        if (kc < min_kpts || kc > max_kpts) continue;
        items_all.push_back({
            {"id", stem},
            {"filename", f},
            {"image_url", std::string("http://127.0.0.1:8000") + dirs.url_prefix + "/" + url_encode(f)},
            {"kpts_count", kc},
        });
    }
    size_t total = items_all.size();
    size_t start = (page - 1) * page_size;
    json paged = json::array();
    for (size_t i = start; i < total && i < start + page_size; ++i) paged.push_back(items_all[i]);
    size_t total_pages = std::max<size_t>(1, (total + page_size - 1) / page_size);
    return {
        {"source", source}, {"total", total}, {"page", page},
        {"page_size", page_size}, {"total_pages", total_pages}, {"items", paged},
    };
}

inline json get_item(const std::string& item_id, const std::string& source, bool& found) {
    auto dirs = get_dataset_paths(source);
    std::error_code ec;
    std::string img_name = item_id + ".jpg";
    fs::path img_path = *dirs.images / utf8_to_path(img_name);
    if (!fs::exists(img_path, ec)) {
        img_name = item_id + ".png";
        img_path = *dirs.images / utf8_to_path(img_name);
    }
    if (!fs::exists(img_path, ec)) {
        found = false;
        return nullptr;
    }
    found = true;

    json bbox = json::array({0.0, 0.0, 1.0, 1.0});
    json kpts = json::object();
    fs::path lbl_path = *dirs.labels / utf8_to_path(item_id + ".txt");
    if (fs::exists(lbl_path, ec)) {
        std::ifstream ifs(lbl_path);
        std::vector<std::string> parts;
        std::string tok;
        while (ifs >> tok) parts.push_back(std::move(tok));
        if (parts.size() >= 5) {
            for (int i = 0; i < 4; ++i) {
                try { bbox[i] = std::stod(parts[i + 1]); } catch (...) {}
            }
            for (int kid = 1; kid <= 33; ++kid) {
                size_t idx = 5 + static_cast<size_t>(kid - 1) * 3;
                if (idx + 2 < parts.size()) {
                    double x = 0, y = 0; int v = 0;
                    try { x = std::stod(parts[idx]); y = std::stod(parts[idx + 1]); v = static_cast<int>(std::stod(parts[idx + 2])); } catch (...) {}
                    if (v > 0 && (x > 0.0 || y > 0.0)) {
                        kpts[std::to_string(kid)] = json::array({round_n(x, 4), round_n(y, 4)});
                    }
                }
            }
        }
    }
    return {
        {"id", item_id},
        {"source", source},
        {"filename", img_name},
        {"image_url", std::string("http://127.0.0.1:8000") + dirs.url_prefix + "/" + url_encode(img_name)},
        {"bbox", bbox},
        {"keypoints", kpts},
    };
}

inline json update_item(const std::string& item_id, const std::string& source, const json& payload) {
    auto dirs = get_dataset_paths(source);
    std::unordered_map<int, std::pair<double, double>> parsed;
    std::vector<double> xs, ys;
    if (payload.contains("keypoints") && payload["keypoints"].is_object()) {
        for (const auto& [k, v] : payload["keypoints"].items()) {
            if (!v.is_array() || v.size() < 2) continue;
            int kid = 0;
            try { kid = std::stoi(k); } catch (...) { continue; }
            double kx = v[0].get<double>(), ky = v[1].get<double>();
            parsed[kid] = {kx, ky};
            xs.push_back(kx);
            ys.push_back(ky);
        }
    }
    double cx = 0.5, cy = 0.5, bw = 1.0, bh = 1.0;
    if (!xs.empty()) {
        auto [mnx, mxx] = std::minmax_element(xs.begin(), xs.end());
        auto [mny, mxy] = std::minmax_element(ys.begin(), ys.end());
        double x1 = std::max(0.0, *mnx - 0.02), x2 = std::min(1.0, *mxx + 0.02);
        double y1 = std::max(0.0, *mny - 0.02), y2 = std::min(1.0, *mxy + 0.02);
        cx = 0.5 * (x1 + x2); cy = 0.5 * (y1 + y2);
        bw = std::max(0.01, x2 - x1); bh = std::max(0.01, y2 - y1);
    }

    fs::path lbl_path = *dirs.labels / utf8_to_path(item_id + ".txt");
    std::ofstream ofs(lbl_path);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "0 %.6f %.6f %.6f %.6f", cx, cy, bw, bh);
    ofs << buf;
    for (int kid = 1; kid <= 33; ++kid) {
        auto it = parsed.find(kid);
        if (it != parsed.end()) {
            std::snprintf(buf, sizeof(buf), " %.6f %.6f 2", it->second.first, it->second.second);
        } else {
            std::snprintf(buf, sizeof(buf), " 0.000000 0.000000 0");
        }
        ofs << buf;
    }
    ofs << "\n";
    return {{"status", "updated"}, {"id", item_id}, {"source", source}, {"kpts_count", parsed.size()}};
}

inline json delete_item(const std::string& item_id, const std::string& source, bool& deleted_any) {
    auto dirs = get_dataset_paths(source);
    std::error_code ec;
    json deleted = json::array();
    struct Target { const fs::path* dir; const char* ext; };
    const Target targets[] = {
        {dirs.images, ".jpg"}, {dirs.images, ".png"}, {dirs.labels, ".txt"}, {dirs.preview, "_preview.jpg"}
    };
    for (const auto& t : targets) {
        fs::path p = *t.dir / utf8_to_path(item_id + t.ext);
        if (fs::exists(p, ec) && fs::remove(p, ec)) deleted.push_back(item_id + t.ext);
    }
    deleted_any = !deleted.empty();
    return {{"status", "deleted"}, {"id", item_id}, {"source", source}, {"deleted_files", deleted}};
}

inline json batch_delete(const std::string& source, const json& payload) {
    if (!payload.contains("ids") || !payload["ids"].is_array() || payload["ids"].empty()) {
        return {{"deleted_count", 0}, {"status", "no items specified"}};
    }
    size_t cnt = 0;
    bool dummy = false;
    for (const auto& idv : payload["ids"]) {
        if (idv.is_string()) {
            delete_item(idv.get<std::string>(), source, dummy);
            ++cnt;
        }
    }
    return {{"deleted_count", cnt}, {"source", source}, {"status", "ok"}};
}

} // namespace pv::dataset
