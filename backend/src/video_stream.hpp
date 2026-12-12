#pragma once

#include "config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <windows.h>

namespace pv {

struct VideoHeader {
    double fps = 30.0;
    size_t total = 0;
    size_t w = 0;
    size_t h = 0;
};

inline double parse_fps_str(const std::string& s) {
    auto slash = s.find('/');
    if (slash != std::string::npos) {
        try {
            double n = std::stod(s.substr(0, slash));
            double d = std::stod(s.substr(slash + 1));
            if (d > 0.0) {
                double v = n / d;
                if (v >= 1.0 && v <= 240.0) return v;
            }
        } catch (...) {}
    } else {
        try {
            double v = std::stod(s);
            if (v >= 1.0 && v <= 240.0) return v;
        } catch (...) {}
    }
    return 30.0;
}

inline VideoHeader probe_video_header(const fs::path& video_path) {
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) {
        throw std::runtime_error("CreatePipe failed for ffprobe");
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);

    std::wstring cmd = L"ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 \"" +
                       video_path.wstring() + L"\"";

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    si.hStdInput = INVALID_HANDLE_VALUE;

    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(wr);
    if (!ok) {
        CloseHandle(rd);
        throw std::runtime_error("CreateProcessW failed for ffprobe on " + path_to_utf8(video_path));
    }

    std::string out;
    char buf[512];
    DWORD got = 0;
    while (ReadFile(rd, buf, sizeof(buf), &got, nullptr) && got > 0) {
        out.append(buf, got);
    }
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, 10000);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    std::istringstream iss(out);
    std::string line;
    std::getline(iss, line);
    std::vector<std::string> parts;
    std::istringstream lss(line);
    std::string tok;
    while (std::getline(lss, tok, ',')) {
        while (!tok.empty() && (tok.back() == '\r' || tok.back() == '\n' || tok.back() == ' ')) tok.pop_back();
        parts.push_back(tok);
    }
    if (parts.size() < 3) {
        throw std::runtime_error("Unexpected ffprobe output: " + out);
    }
    VideoHeader hdr;
    try { hdr.w = std::stoull(parts[0]); } catch (...) {}
    try { hdr.h = std::stoull(parts[1]); } catch (...) {}
    hdr.fps = parse_fps_str(parts[2]);
    if (parts.size() >= 4) {
        try { hdr.total = std::stoull(parts[3]); } catch (...) {}
    }
    if (hdr.w == 0 || hdr.h == 0) {
        throw std::runtime_error("Invalid video dimensions for " + path_to_utf8(video_path));
    }
    return hdr;
}

class FfmpegFrameStream {
public:
    size_t out_w = 0;
    size_t out_h = 0;

    FfmpegFrameStream(const fs::path& video_path, const VideoHeader& hdr, size_t max_w, size_t max_h) {
        bool use_scale = (hdr.w > max_w || hdr.h > max_h);
        out_w = use_scale ? max_w : hdr.w;
        out_h = use_scale ? max_h : hdr.h;
        frame_bytes_ = out_w * out_h * 3;
        inv_fps_ = 1.0 / hdr.fps;

        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;

        HANDLE wr = nullptr;
        // Large 4MB pipe buffer to prevent FFmpeg stalls while waiting on consumer
        if (!CreatePipe(&rd_, &wr, &sa, static_cast<DWORD>(std::min<size_t>(frame_bytes_ * 4, 8 * 1024 * 1024)))) {
            throw std::runtime_error("CreatePipe failed for ffmpeg");
        }
        SetHandleInformation(rd_, HANDLE_FLAG_INHERIT, 0);

        std::wstringstream cmd_ss;
        cmd_ss << L"ffmpeg -hide_banner -loglevel error -threads 4 -i \""
               << video_path.wstring() << L"\" -fps_mode passthrough ";
        if (use_scale) {
            cmd_ss << L"-vf scale=" << out_w << L":" << out_h << L":flags=fast_bilinear ";
        }
        cmd_ss << L"-pix_fmt bgr24 -f rawvideo pipe:1";
        std::wstring cmd = cmd_ss.str();

        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = wr;
        si.hStdError = nullptr;
        si.hStdInput = INVALID_HANDLE_VALUE;

        BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi_);
        CloseHandle(wr);
        if (!ok) {
            CloseHandle(rd_);
            rd_ = nullptr;
            throw std::runtime_error("CreateProcessW failed for ffmpeg on " + path_to_utf8(video_path));
        }
        started_ = true;
    }

    ~FfmpegFrameStream() {
        if (rd_) {
            CloseHandle(rd_);
            rd_ = nullptr;
        }
        if (started_) {
            TerminateProcess(pi_.hProcess, 0);
            WaitForSingleObject(pi_.hProcess, 2000);
            CloseHandle(pi_.hThread);
            CloseHandle(pi_.hProcess);
        }
    }

    FfmpegFrameStream(const FfmpegFrameStream&) = delete;
    FfmpegFrameStream& operator=(const FfmpegFrameStream&) = delete;

    bool next_frame(size_t& out_idx, double& out_t, std::vector<uint8_t>& out_buf) {
        out_buf.resize(frame_bytes_);
        size_t got_total = 0;
        while (got_total < frame_bytes_) {
            DWORD chunk = static_cast<DWORD>(std::min<size_t>(frame_bytes_ - got_total, 1 << 20));
            DWORD got = 0;
            if (!ReadFile(rd_, out_buf.data() + got_total, chunk, &got, nullptr) || got == 0) {
                break;
            }
            got_total += got;
        }
        if (got_total < frame_bytes_) return false;
        out_idx = idx_++;
        out_t = static_cast<double>(out_idx) * inv_fps_;
        return true;
    }

private:
    HANDLE rd_ = nullptr;
    PROCESS_INFORMATION pi_{};
    bool started_ = false;
    size_t frame_bytes_ = 0;
    double inv_fps_ = 1.0 / 30.0;
    size_t idx_ = 0;
};

// Fast OpenMP-parallel 8-bit fixed-point bilinear resize (BGR24 -> BGR24)
inline std::vector<uint8_t> resize_bgr_bilinear(
    const uint8_t* src,
    size_t src_w,
    size_t src_h,
    size_t dst_w,
    size_t dst_h) {
    if (src_w == dst_w && src_h == dst_h) {
        return std::vector<uint8_t>(src, src + src_w * src_h * 3);
    }
    std::vector<uint8_t> dst(dst_w * dst_h * 3);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const size_t max_sx = src_w - 1;
    const size_t max_sy = src_h - 1;

    std::vector<size_t> x0s(dst_w), x1s(dst_w);
    std::vector<uint32_t> wxs(dst_w);
    for (size_t dx = 0; dx < dst_w; ++dx) {
        float gx = std::max(0.0f, (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f);
        size_t x0 = std::min(static_cast<size_t>(gx), max_sx);
        size_t x1 = std::min(x0 + 1, max_sx);
        uint32_t wx = static_cast<uint32_t>(std::clamp(gx - static_cast<float>(x0), 0.0f, 1.0f) * 256.0f + 0.5f);
        x0s[dx] = x0 * 3;
        x1s[dx] = x1 * 3;
        wxs[dx] = wx;
    }

    const size_t src_stride = src_w * 3;
    const size_t dst_stride = dst_w * 3;

    #pragma omp parallel for schedule(static) if(dst_h >= 128)
    for (int64_t dy = 0; dy < static_cast<int64_t>(dst_h); ++dy) {
        float gy = std::max(0.0f, (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f);
        size_t y0 = std::min(static_cast<size_t>(gy), max_sy);
        size_t y1 = std::min(y0 + 1, max_sy);
        uint32_t wy = static_cast<uint32_t>(std::clamp(gy - static_cast<float>(y0), 0.0f, 1.0f) * 256.0f + 0.5f);
        uint32_t iwy = 256u - wy;

        const uint8_t* row0 = src + y0 * src_stride;
        const uint8_t* row1 = src + y1 * src_stride;
        uint8_t* out_row = dst.data() + static_cast<size_t>(dy) * dst_stride;

        for (size_t dx = 0; dx < dst_w; ++dx) {
            size_t i0 = x0s[dx];
            size_t i1 = x1s[dx];
            uint32_t wx = wxs[dx];
            uint32_t iwx = 256u - wx;
            size_t o = dx * 3;

            uint32_t t0 = row0[i0] * iwx + row0[i1] * wx;
            uint32_t b0 = row1[i0] * iwx + row1[i1] * wx;
            out_row[o] = static_cast<uint8_t>((t0 * iwy + b0 * wy + 32768u) >> 16);

            uint32_t t1 = row0[i0 + 1] * iwx + row0[i1 + 1] * wx;
            uint32_t b1 = row1[i0 + 1] * iwx + row1[i1 + 1] * wx;
            out_row[o + 1] = static_cast<uint8_t>((t1 * iwy + b1 * wy + 32768u) >> 16);

            uint32_t t2 = row0[i0 + 2] * iwx + row0[i1 + 2] * wx;
            uint32_t b2 = row1[i0 + 2] * iwx + row1[i1 + 2] * wx;
            out_row[o + 2] = static_cast<uint8_t>((t2 * iwy + b2 * wy + 32768u) >> 16);
        }
    }
    return dst;
}

} // namespace pv
