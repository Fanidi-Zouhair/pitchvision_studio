export interface ModelOption {
  id: string;
  label: string;
  file: string;
}

export interface VideoItem {
  filename: string;
  size_mb: number;
  source: string;
}

export interface Player2D {
  id: number;
  x: number;
  y: number;
  team: string;
  conf: number;
}

export type KeypointTuple = [number, number, number, number, number?]; // [id, nx, ny, conf, ok]
export type PlayerBoxTuple = [number, number, number, number, number, string?]; // [nx1, ny1, nx2, ny2, conf, team]

export interface FrameEntry {
  frame: number;
  t?: number;
  radar_status: string;
  inliers: number;
  reproj_px: number;
  kpts_img: KeypointTuple[];
  kpts_2d: [number, number, number][];
  fov: [number, number][];
  wireframe: [number, number][][];
  players_img: PlayerBoxTuple[];
  players: Player2D[];
  ball: [number, number] | null;
}

export interface PipelineTimings {
  stage1_sec?: number;
  decode?: { total_sec: number; ms_per_frame: number; fps: number };
  keypoints?: { frames: number; latency_ms: number; ms_per_frame: number; fps: number; span_sec: number };
  players?: { frames: number; latency_ms: number; ms_per_frame: number; fps: number; span_sec: number };
  post_sec?: number;
  post_ms_per_frame?: number;
  total_sec?: number;
  total_ms_per_frame?: number;
}

export interface MatchSummary {
  total_frames: number;
  radar_ok_pct: number;
  tracked_players?: number;
  distances_m?: Record<string, number>;
}

export interface LastMetrics {
  modelLabel: string;
  elapsed: number;
  avgFps: number;
  msPerFrame: number;
  jitterPx: number;
  timings: PipelineTimings | null;
}

export interface LeaderboardRow {
  model_id: string;
  model_label: string;
  schema: string;
  analysis_url: string;
  elapsed_sec: number;
  avg_fps: number;
  ms_per_frame: number;
  jitter_px: number;
  radar_ok_pct: number;
  gt_frames_count: number;
  gt_pts_total: number;
  gt_pts_matched: number;
  gt_recall_pct: number | null;
  gt_mean_px: number | null;
  gt_pck5_pct: number | null;
  gt_pck10_pct: number | null;
}

export interface DatasetListItem {
  id: string;
  filename: string;
  image_url: string;
  kpts_count: number;
}

export interface DatasetItemDetail {
  id: string;
  source: string;
  filename: string;
  image_url: string;
  bbox: [number, number, number, number];
  keypoints: Record<string, [number, number]>;
}
