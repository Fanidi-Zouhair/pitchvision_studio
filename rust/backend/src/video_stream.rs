//! High-throughput single-pass video decoding via FFmpeg pipe + fast bilinear resize.

use anyhow::{bail, Context, Result};
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};

#[derive(Debug, Clone)]
pub struct VideoHeader {
    pub fps: f64,
    pub total: usize,
    pub w: usize,
    pub h: usize,
}

fn parse_fps_str(s: &str) -> f64 {
    let s = s.trim();
    if let Some((num, den)) = s.split_once('/') {
        let n = num.parse::<f64>().unwrap_or(30.0);
        let d = den.parse::<f64>().unwrap_or(1.0);
        if d > 0.0 {
            let v = n / d;
            if (1.0..=240.0).contains(&v) {
                return v;
            }
        }
    } else if let Ok(v) = s.parse::<f64>() {
        if (1.0..=240.0).contains(&v) {
            return v;
        }
    }
    30.0
}

pub fn probe_video_header(video_path: &Path) -> Result<VideoHeader> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "csv=p=0",
        ])
        .arg(video_path)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .context("Failed to run ffprobe")?;

    if !out.status.success() {
        bail!("ffprobe failed on {}", video_path.display());
    }

    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next().unwrap_or("").trim();
    let parts: Vec<&str> = line.split(',').collect();
    if parts.len() < 3 {
        bail!("Unexpected ffprobe output: {line}");
    }

    let w = parts[0].trim().parse::<usize>().unwrap_or(0);
    let h = parts[1].trim().parse::<usize>().unwrap_or(0);
    let fps = parse_fps_str(parts[2]);
    let total = parts
        .get(3)
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);

    if w == 0 || h == 0 {
        bail!("Invalid video dimensions ({w}x{h}) for {}", video_path.display());
    }

    Ok(VideoHeader { fps, total, w, h })
}

pub struct FfmpegFrameStream {
    child: Child,
    stdout: std::process::ChildStdout,
    pub out_w: usize,
    pub out_h: usize,
    frame_bytes: usize,
    inv_fps: f64,
    idx: usize,
}

impl FfmpegFrameStream {
    pub fn open(video_path: &Path, hdr: &VideoHeader, max_w: usize, max_h: usize) -> Result<Self> {
        let (out_w, out_h, use_scale) = if hdr.w > max_w || hdr.h > max_h {
            (max_w, max_h, true)
        } else {
            (hdr.w, hdr.h, false)
        };

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "4",
            "-i",
        ])
        .arg(video_path)
        .args(["-fps_mode", "passthrough"]);

        if use_scale {
            cmd.args(["-vf", &format!("scale={out_w}:{out_h}:flags=fast_bilinear")]);
        }

        cmd.args(["-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut child = cmd.spawn().context("Failed to spawn ffmpeg")?;
        let stdout = child.stdout.take().context("Missing ffmpeg stdout")?;

        Ok(Self {
            child,
            stdout,
            out_w,
            out_h,
            frame_bytes: out_w * out_h * 3,
            inv_fps: 1.0 / hdr.fps,
            idx: 0,
        })
    }

    pub fn next_frame(&mut self) -> Result<Option<(usize, f64, Vec<u8>)>> {
        let mut buf = vec![0u8; self.frame_bytes];
        let mut read = 0usize;
        while read < self.frame_bytes {
            match self.stdout.read(&mut buf[read..]) {
                Ok(0) => break,
                Ok(n) => read += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        if read < self.frame_bytes {
            return Ok(None);
        }
        let i = self.idx;
        self.idx += 1;
        Ok(Some((i, i as f64 * self.inv_fps, buf)))
    }
}

impl Drop for FfmpegFrameStream {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Fast rayon-parallel bilinear resize (16-bit fixed-point) of packed BGR24 (`src_w x src_h`) to (`dst_w x dst_h`).
pub fn resize_bgr_bilinear(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    use rayon::prelude::*;
    let mut dst = vec![0u8; dst_w * dst_h * 3];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let max_sx = src_w.saturating_sub(1);
    let max_sy = src_h.saturating_sub(1);

    let mut x0s = Vec::with_capacity(dst_w);
    let mut x1s = Vec::with_capacity(dst_w);
    let mut wxs = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let gx = ((dx as f32 + 0.5) * scale_x - 0.5).max(0.0);
        let x0 = (gx.floor() as usize).min(max_sx);
        let x1 = (x0 + 1).min(max_sx);
        let wx = ((gx - x0 as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
        x0s.push(x0 * 3);
        x1s.push(x1 * 3);
        wxs.push(wx);
    }

    let src_stride = src_w * 3;
    let dst_stride = dst_w * 3;
    dst.par_chunks_exact_mut(dst_stride)
        .enumerate()
        .for_each(|(dy, out_row)| {
            let gy = ((dy as f32 + 0.5) * scale_y - 0.5).max(0.0);
            let y0 = (gy.floor() as usize).min(max_sy);
            let y1 = (y0 + 1).min(max_sy);
            let wy = ((gy - y0 as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
            let iwy = 256 - wy;
            let row0 = &src[y0 * src_stride..(y0 + 1) * src_stride];
            let row1 = &src[y1 * src_stride..(y1 + 1) * src_stride];

            for dx in 0..dst_w {
                let i0 = x0s[dx];
                let i1 = x1s[dx];
                let wx = wxs[dx];
                let iwx = 256 - wx;
                let o = dx * 3;
                let top0 = row0[i0] as u32 * iwx + row0[i1] as u32 * wx;
                let bot0 = row1[i0] as u32 * iwx + row1[i1] as u32 * wx;
                out_row[o] = ((top0 * iwy + bot0 * wy + 32768) >> 16) as u8;

                let top1 = row0[i0 + 1] as u32 * iwx + row0[i1 + 1] as u32 * wx;
                let bot1 = row1[i0 + 1] as u32 * iwx + row1[i1 + 1] as u32 * wx;
                out_row[o + 1] = ((top1 * iwy + bot1 * wy + 32768) >> 16) as u8;

                let top2 = row0[i0 + 2] as u32 * iwx + row0[i1 + 2] as u32 * wx;
                let bot2 = row1[i0 + 2] as u32 * iwx + row1[i1 + 2] as u32 * wx;
                out_row[o + 2] = ((top2 * iwy + bot2 * wy + 32768) >> 16) as u8;
            }
        });
    dst
}
