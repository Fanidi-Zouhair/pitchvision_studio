import { createEffect, createSignal, For, onCleanup, Show } from 'solid-js';
import type { JSX } from 'solid-js';
import DatasetCuratorTab from './components/DatasetCuratorTab';
import TacticalPitch2D from './components/TacticalPitch2D';
import {
  API_BASE,
  KEYPOINT_LABELS_33,
  LEGACY39_TO_NATIVE33,
  SKELETON_33,
  SKELETON_39,
} from './constants';
import type {
  FrameEntry,
  LastMetrics,
  LeaderboardRow,
  MatchSummary,
  ModelOption,
  VideoItem,
} from './types';

function findNearestFrameIdx(tl: FrameEntry[], mediaTime: number, fallbackFps: number): number {
  const n = tl.length;
  if (n === 0) return -1;
  if (tl[0].t === undefined) {
    return Math.min(n - 1, Math.max(0, Math.round(mediaTime * (fallbackFps || 30))));
  }
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((tl[mid].t ?? 0) < mediaTime) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs((tl[lo - 1].t ?? 0) - mediaTime) <= Math.abs((tl[lo].t ?? 0) - mediaTime)) {
    return lo - 1;
  }
  return lo;
}

const btnMini: JSX.CSSProperties = {
  background: '#1e293b',
  color: '#f8fafc',
  border: '1px solid #334155',
  'border-radius': '6px',
  padding: '5px 10px',
  'font-size': '12px',
  'font-weight': 700,
  cursor: 'pointer',
};

const thStyle: JSX.CSSProperties = { padding: '8px 10px', 'font-size': '12px' };
const tdStyle: JSX.CSSProperties = { padding: '8px 10px' };

export default function App() {
  const [activeTab, setActiveTab] = createSignal<'studio' | 'testlab' | 'dataset'>('studio');

  const [models, setModels] = createSignal<ModelOption[]>([]);
  const [playerModels, setPlayerModels] = createSignal<ModelOption[]>([]);
  const [availableVideos, setAvailableVideos] = createSignal<VideoItem[]>([]);
  const [selectedModel, setSelectedModel] = createSignal('model_D');
  const [selectedPlayerModel, setSelectedPlayerModel] = createSignal('auto');
  const [currentFilename, setCurrentFilename] = createSignal('');
  const [videoUrl, setVideoUrl] = createSignal<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = createSignal(false);
  const [status, setStatus] = createSignal('Chargement des modèles et de la vidéo par défaut...');

  const [timeline, setTimeline] = createSignal<FrameEntry[]>([]);
  const [schema, setSchema] = createSignal('native33');
  const [fps, setFps] = createSignal(30);
  const [curFrameIdx, setCurFrameIdx] = createSignal(1);
  const [curFrame, setCurFrame] = createSignal<FrameEntry | null>(null);
  const [summary, setSummary] = createSignal<MatchSummary | null>(null);
  const [lastMetrics, setLastMetrics] = createSignal<LastMetrics | null>(null);

  const [showKeypoints, setShowKeypoints] = createSignal(true);
  const [showWireframe, setShowWireframe] = createSignal(true);
  const [showPlayers, setShowPlayers] = createSignal(true);
  const [showOutliers, setShowOutliers] = createSignal(false);

  // Test Lab GT state
  const [userGtFrames, setUserGtFrames] = createSignal<Record<string, Record<string, [number, number]>>>({});
  const [gtDirty, setGtDirty] = createSignal(false);
  const [gtNotice, setGtNotice] = createSignal('');
  const [selectedKptId, setSelectedKptId] = createSignal('1');
  const [draggingKptId, setDraggingKptId] = createSignal<string | null>(null);
  const [showPredsInLab, setShowPredsInLab] = createSignal(true);

  const [isBenchmarking, setIsBenchmarking] = createSignal(false);
  const [forceRecalc, setForceRecalc] = createSignal(false);
  const [leaderboard, setLeaderboard] = createSignal<LeaderboardRow[]>([]);
  const [leaderboardHasGt, setLeaderboardHasGt] = createSignal(false);

  let videoEl: HTMLVideoElement | undefined;
  let studioCanvasEl: HTMLCanvasElement | undefined;
  let labVideoEl: HTMLVideoElement | undefined;
  let labCanvasEl: HTMLCanvasElement | undefined;
  let videoDims = { cw: 0, ch: 0 };
  let lastStateIdx = -1;

  const fetchUserGt = async (fname: string) => {
    if (!fname) return;
    try {
      const res = await fetch(`${API_BASE}/api/gt?filename=${encodeURIComponent(fname)}`);
      if (res.ok) {
        const data = await res.json();
        setUserGtFrames(data.frames || {});
        setGtDirty(false);
      }
    } catch {
      // ignore
    }
  };

  const loadAnalysisResponse = async (data: any) => {
    setVideoUrl(data.video_url);
    setCurrentFilename(data.filename || '');
    setSummary(data.summary);
    setSchema(data.schema || 'native33');
    setLastMetrics({
      modelLabel: data.model_label,
      elapsed: data.elapsed_sec,
      avgFps: data.avg_fps,
      msPerFrame: data.ms_per_frame,
      jitterPx: data.jitter_px,
      timings: data.timings || null,
    });
    const tlRes = await fetch(data.analysis_url);
    const tlData = await tlRes.json();
    const tl: FrameEntry[] = tlData.timeline || [];
    setTimeline(tl);
    setFps(tlData.fps || 30);
    if (tl.length > 0) {
      setCurFrame(tl[0]);
      setCurFrameIdx(tl[0].frame || 1);
    }
    setStatus(
      `[${data.model_label}] Terminé en ${data.elapsed_sec}s (${data.avg_fps} FPS • ${data.ms_per_frame}ms) | Radar OK: ${data.summary.radar_ok_pct}% | Jitter: ${data.jitter_px}px`
    );
  };

  // Startup fetch
  createEffect(() => {
    let active = true;
    fetch(`${API_BASE}/api/models`)
      .then((r) => r.json())
      .then((d) => {
        if (!active) return;
        const list: ModelOption[] = d.models || [];
        setModels(list);
        if (list.length > 0) setSelectedModel(list[0].id);
        const plist: ModelOption[] = d.player_models || [];
        setPlayerModels(plist);
        if (plist.length > 0) setSelectedPlayerModel(plist[0].id);
        setAvailableVideos(d.videos || []);
        if (d.default_video?.filename && d.default_video?.video_url) {
          setCurrentFilename(d.default_video.filename);
          setVideoUrl(d.default_video.video_url);
          fetchUserGt(d.default_video.filename);
          setStatus(`Vidéo par défaut prête: "${d.default_video.filename}" — cliquez sur "▶ Analyser" ou choisissez une autre vidéo.`);
        } else {
          setStatus('Prêt — choisissez un modèle et une vidéo (.webm, .mp4, .mkv, .mov).');
        }
      })
      .catch(() => {
        if (active) setStatus('Erreur: Backend non joignable sur http://127.0.0.1:8000');
      });
    onCleanup(() => { active = false; });
  });

  const handleSelectLibraryVideo = async (fname: string) => {
    if (!fname) return;
    setStatus(`Préparation de "${fname}"...`);
    try {
      const res = await fetch(`${API_BASE}/api/select-video?filename=${encodeURIComponent(fname)}`, { method: 'POST' });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setCurrentFilename(data.filename);
      setVideoUrl(data.video_url);
      setTimeline([]);
      setCurFrame(null);
      setSummary(null);
      setLeaderboard([]);
      await fetchUserGt(data.filename);
      setStatus(`Vidéo chargée: "${data.filename}" — cliquez sur "▶ Analyser".`);
    } catch (err) {
      setStatus(`Erreur sélection vidéo: ${String(err)}`);
    }
  };

  const handleAnalyzeExisting = async () => {
    const mid = selectedModel();
    const fname = currentFilename();
    if (!fname) return;
    setIsAnalyzing(true);
    setStatus(`Analyse de "${fname}" avec [${mid}] + [${selectedPlayerModel()}] sur OpenVINO (Rust)...`);
    try {
      const res = await fetch(
        `${API_BASE}/api/analyze-existing?filename=${encodeURIComponent(fname)}&model_id=${encodeURIComponent(mid)}&player_model_id=${encodeURIComponent(selectedPlayerModel())}`,
        { method: 'POST' }
      );
      if (!res.ok) throw new Error(await res.text());
      await loadAnalysisResponse(await res.json());
    } catch (err) {
      setStatus(`Erreur pendant l’analyse: ${String(err)}`);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleUpload = async (e: Event) => {
    const input = e.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    setIsAnalyzing(true);
    setStatus(`Upload + Analyse de "${file.name}" avec [${selectedModel()}]...`);
    const form = new FormData();
    form.append('file', file);
    try {
      const res = await fetch(
        `${API_BASE}/api/analyze?model_id=${encodeURIComponent(selectedModel())}&player_model_id=${encodeURIComponent(selectedPlayerModel())}`,
        { method: 'POST', body: form }
      );
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      await loadAnalysisResponse(data);
      await fetchUserGt(data.filename || file.name);
      setLeaderboard([]);
    } catch (err) {
      setStatus(`Erreur upload/analyse: ${String(err)}`);
    } finally {
      setIsAnalyzing(false);
      input.value = '';
    }
  };

  // Zero-VDOM 60fps Canvas2D Studio Overlay
  const drawStudioOverlay = (frameData: FrameEntry | null) => {
    if (!studioCanvasEl || !videoEl) return;
    let { cw, ch } = videoDims;
    if (cw === 0 || ch === 0) {
      const rect = videoEl.getBoundingClientRect();
      cw = Math.round(rect.width);
      ch = Math.round(rect.height);
      videoDims = { cw, ch };
    }
    if (cw === 0 || ch === 0) return;
    if (studioCanvasEl.width !== cw || studioCanvasEl.height !== ch) {
      studioCanvasEl.width = cw;
      studioCanvasEl.height = ch;
    }
    const ctx = studioCanvasEl.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, cw, ch);
    if (!frameData) return;

    if (showWireframe() && frameData.wireframe?.length) {
      ctx.save();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.78)';
      ctx.lineWidth = 2;
      for (const poly of frameData.wireframe) {
        if (poly.length < 2) continue;
        ctx.beginPath();
        ctx.moveTo(poly[0][0] * cw, poly[0][1] * ch);
        for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i][0] * cw, poly[i][1] * ch);
        ctx.stroke();
      }
      ctx.restore();
    }

    if (showKeypoints() && frameData.kpts_img?.length) {
      const okMap: Record<number, [number, number, number]> = {};
      for (const item of frameData.kpts_img) {
        const [id, nx, ny, conf, ok = 1] = item;
        if (ok === 1) okMap[id] = [nx * cw, ny * ch, conf];
      }
      if (!showWireframe()) {
        const edges = schema() === 'native33' ? SKELETON_33 : SKELETON_39;
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
        ctx.lineWidth = 2;
        for (const [a, b] of edges) {
          if (okMap[a] && okMap[b]) {
            ctx.beginPath();
            ctx.moveTo(okMap[a][0], okMap[a][1]);
            ctx.lineTo(okMap[b][0], okMap[b][1]);
            ctx.stroke();
          }
        }
      }
      ctx.font = '600 11px system-ui, monospace';
      for (const item of frameData.kpts_img) {
        const [id, nx, ny, conf, ok = 1] = item;
        if (ok === 0 && !showOutliers()) continue;
        const x = nx * cw;
        const y = ny * ch;
        ctx.beginPath();
        ctx.arc(x, y, ok === 1 ? 6 : 5, 0, Math.PI * 2);
        ctx.fillStyle = ok === 1 ? 'rgba(34, 197, 94, 0.28)' : 'rgba(239, 68, 68, 0.30)';
        ctx.fill();
        ctx.beginPath();
        ctx.arc(x, y, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = ok === 1 ? (conf >= 0.5 ? '#4ade80' : '#facc15') : '#ef4444';
        ctx.fill();
        ctx.strokeStyle = '#090d12';
        ctx.lineWidth = 1.2;
        ctx.stroke();
        const label = `P${id}`;
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = 'rgba(9, 13, 18, 0.72)';
        ctx.fillRect(x + 6, y - 14, tw + 6, 14);
        ctx.fillStyle = ok === 1 ? '#f8fafc' : '#fca5a5';
        ctx.fillText(label, x + 9, y - 3);
      }
    }

    if (showPlayers() && frameData.players_img?.length) {
      ctx.save();
      ctx.lineWidth = 2;
      ctx.font = '700 10px system-ui, monospace';
      for (const box of frameData.players_img) {
        const [nx1, ny1, nx2, ny2, conf = 0, team = 'P'] = box;
        const x1 = nx1 * cw;
        const y1 = ny1 * ch;
        const bw = (nx2 - nx1) * cw;
        const bh = (ny2 - ny1) * ch;
        const cx = x1 + bw * 0.5;
        const fy = y1 + bh;
        const strokeCol =
          team === 'A' ? 'rgba(56, 189, 248, 0.95)' :
          team === 'B' ? 'rgba(244, 63, 94, 0.95)' :
          team === 'REF' ? 'rgba(234, 179, 8, 0.95)' :
          'rgba(34, 211, 238, 0.92)';
        const textCol =
          team === 'A' ? '#7dd3fc' :
          team === 'B' ? '#fda4af' :
          team === 'REF' ? '#fde047' :
          '#67e8f9';
        ctx.strokeStyle = strokeCol;
        ctx.strokeRect(x1, y1, bw, bh);
        ctx.beginPath();
        ctx.arc(cx, fy, 3, 0, Math.PI * 2);
        ctx.fillStyle = textCol;
        ctx.fill();
        const tag = `${team === 'P' ? '' : `${team} `}${Math.round(conf * 100)}%`;
        const tw = ctx.measureText(tag).width;
        ctx.fillStyle = 'rgba(8, 15, 24, 0.78)';
        ctx.fillRect(x1, Math.max(0, y1 - 13), tw + 6, 13);
        ctx.fillStyle = textCol;
        ctx.fillText(tag, x1 + 3, Math.max(10, y1 - 3));
      }
      ctx.restore();
    }
  };

  // Fine-grained RVFC video sync effect
  createEffect(() => {
    const tab = activeTab();
    const tl = timeline();
    const curFps = fps();
    videoUrl();
    showKeypoints();
    showWireframe();
    showPlayers();
    showOutliers();
    schema();

    if (tab !== 'studio' || !videoEl) return;
    const video = videoEl;
    lastStateIdx = -1;

    const syncAtTime = (mediaTime: number) => {
      if (tl.length === 0) {
        drawStudioOverlay(null);
        return;
      }
      const idx = findNearestFrameIdx(tl, mediaTime, curFps);
      if (idx < 0) return;
      const fData = tl[idx];
      drawStudioOverlay(fData);
      if (idx !== lastStateIdx) {
        lastStateIdx = idx;
        setCurFrame(fData);
        setCurFrameIdx(fData.frame || idx + 1);
      }
    };

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          videoDims = { cw: Math.round(entry.contentRect.width), ch: Math.round(entry.contentRect.height) };
        }
        syncAtTime(video.currentTime || 0);
      });
      ro.observe(video);
    }

    let rvfcId: number | null = null;
    let rafId: number | null = null;
    const vAny = video as any;
    const hasRVFC = typeof vAny.requestVideoFrameCallback === 'function';

    const onVideoFrame = (_now: number, meta: { mediaTime: number }) => {
      syncAtTime(meta.mediaTime);
      rvfcId = vAny.requestVideoFrameCallback(onVideoFrame);
    };
    const onRaf = () => {
      if (!video.paused && !video.ended) syncAtTime(video.currentTime || 0);
      rafId = requestAnimationFrame(onRaf);
    };
    const onEvent = () => {
      lastStateIdx = -1;
      syncAtTime(video.currentTime || 0);
    };

    onEvent();
    video.addEventListener('seeked', onEvent);
    video.addEventListener('seeking', onEvent);
    video.addEventListener('pause', onEvent);
    video.addEventListener('loadeddata', onEvent);
    if (hasRVFC) rvfcId = vAny.requestVideoFrameCallback(onVideoFrame);
    else rafId = requestAnimationFrame(onRaf);

    onCleanup(() => {
      ro?.disconnect();
      if (rvfcId !== null && hasRVFC) vAny.cancelVideoFrameCallback(rvfcId);
      if (rafId !== null) cancelAnimationFrame(rafId);
      video.removeEventListener('seeked', onEvent);
      video.removeEventListener('seeking', onEvent);
      video.removeEventListener('pause', onEvent);
      video.removeEventListener('loadeddata', onEvent);
    });
  });

  // Test Lab helpers
  const frameKey = () => String(curFrameIdx());
  const currentGtPoints = () => userGtFrames()[frameKey()] || {};

  const seekLabToFrame = (targetFrame: number) => {
    const tl = timeline();
    const maxF = tl.length > 0 ? tl.length : 500;
    const clamped = Math.max(1, Math.min(maxF, targetFrame));
    setCurFrameIdx(clamped);
    if (tl.length > 0) setCurFrame(tl[Math.min(tl.length - 1, clamped - 1)]);
    if (labVideoEl) {
      labVideoEl.pause();
      labVideoEl.currentTime = Math.max(0, (clamped - 1) / (fps() || 30));
    }
  };

  const drawLabCanvas = () => {
    if (!labCanvasEl || !labVideoEl) return;
    const rect = labVideoEl.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const cw = Math.round(rect.width);
    const ch = Math.round(rect.height);
    if (labCanvasEl.width !== cw || labCanvasEl.height !== ch) {
      labCanvasEl.width = cw;
      labCanvasEl.height = ch;
    }
    const ctx = labCanvasEl.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, cw, ch);

    const tl = timeline();
    const frameData = tl.length > 0 ? tl[Math.min(tl.length - 1, Math.max(0, curFrameIdx() - 1))] : null;
    const predMap33: Record<string, [number, number]> = {};
    if (showPredsInLab() && frameData?.kpts_img?.length) {
      ctx.font = '600 10px system-ui, monospace';
      for (const item of frameData.kpts_img) {
        const [rawId, nx, ny] = item;
        const id33 = schema() === 'legacy39' ? LEGACY39_TO_NATIVE33[rawId] : rawId;
        if (!id33) continue;
        const x = nx * cw;
        const y = ny * ch;
        predMap33[String(id33)] = [x, y];
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.35)';
        ctx.fill();
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.fillStyle = '#7dd3fc';
        ctx.fillText(`P${id33}`, x + 7, y + 10);
      }
    }

    ctx.font = '700 11px system-ui, monospace';
    for (const [kidStr, coords] of Object.entries(currentGtPoints())) {
      const x = coords[0] * cw;
      const y = coords[1] * ch;
      if (showPredsInLab() && predMap33[kidStr]) {
        const [px, py] = predMap33[kidStr];
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(px, py);
        ctx.strokeStyle = 'rgba(251, 146, 60, 0.9)';
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(x, y, draggingKptId() === kidStr ? 10 : 7, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(236, 72, 153, 0.32)';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(x, y, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = '#ec4899';
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.6;
      ctx.stroke();
      const tag = `GT P${kidStr}`;
      const tw = ctx.measureText(tag).width;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
      ctx.fillRect(x + 8, y - 16, tw + 8, 15);
      ctx.fillStyle = '#fbcfe8';
      ctx.fillText(tag, x + 12, y - 5);
    }
  };

  createEffect(() => {
    if (activeTab() !== 'testlab') return;
    timeline();
    curFrameIdx();
    schema();
    showPredsInLab();
    userGtFrames();
    draggingKptId();
    drawLabCanvas();
  });

  const handleCopyPredsToGt = () => {
    const tl = timeline();
    const fData = tl[Math.min(tl.length - 1, Math.max(0, curFrameIdx() - 1))];
    if (!fData?.kpts_img?.length) {
      setGtNotice('Aucune prédiction sur cette frame. Cliquez d’abord sur "▶ Analyser".');
      return;
    }
    const copied = { ...currentGtPoints() };
    for (const item of fData.kpts_img) {
      const [rawId, nx, ny] = item;
      const id33 = schema() === 'legacy39' ? LEGACY39_TO_NATIVE33[rawId] : rawId;
      if (id33) copied[String(id33)] = [Number(nx.toFixed(4)), Number(ny.toFixed(4))];
    }
    setUserGtFrames({ ...userGtFrames(), [frameKey()]: copied });
    setGtDirty(true);
    setGtNotice(`Prédictions copiées sur Frame ${curFrameIdx()} — glissez les points mal placés puis sauvegardez!`);
  };

  const handleClearFrameGt = () => {
    const next = { ...userGtFrames() };
    delete next[frameKey()];
    setUserGtFrames(next);
    setGtDirty(true);
    setGtNotice(`Points GT supprimés pour Frame ${curFrameIdx()}.`);
  };

  const handleRemoveSingleGt = (kidStr: string) => {
    const cur = { ...currentGtPoints() };
    delete cur[kidStr];
    const next = { ...userGtFrames() };
    if (Object.keys(cur).length === 0) delete next[frameKey()];
    else next[frameKey()] = cur;
    setUserGtFrames(next);
    setGtDirty(true);
  };

  const getNormPtr = (e: MouseEvent) => {
    const rect = labCanvasEl!.getBoundingClientRect();
    return {
      nx: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      ny: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
      px: e.clientX - rect.left,
      py: e.clientY - rect.top,
      w: rect.width,
      h: rect.height,
    };
  };

  const handleLabMouseDown = (e: MouseEvent) => {
    if (!labCanvasEl) return;
    const { nx, ny, px, py, w, h } = getNormPtr(e);
    let hitId: string | null = null;
    let bestDist = 14;
    for (const [kidStr, coords] of Object.entries(currentGtPoints())) {
      const d = Math.hypot(coords[0] * w - px, coords[1] * h - py);
      if (d < bestDist) {
        bestDist = d;
        hitId = kidStr;
      }
    }
    if (e.button === 2) {
      if (hitId) handleRemoveSingleGt(hitId);
      return;
    }
    if (hitId) {
      setDraggingKptId(hitId);
      setSelectedKptId(hitId);
    } else {
      setUserGtFrames({
        ...userGtFrames(),
        [frameKey()]: { ...currentGtPoints(), [selectedKptId()]: [Number(nx.toFixed(4)), Number(ny.toFixed(4))] },
      });
      setDraggingKptId(selectedKptId());
      setGtDirty(true);
    }
  };

  const handleLabMouseMove = (e: MouseEvent) => {
    const drag = draggingKptId();
    if (!drag || !labCanvasEl) return;
    const { nx, ny } = getNormPtr(e);
    setUserGtFrames({
      ...userGtFrames(),
      [frameKey()]: { ...currentGtPoints(), [drag]: [Number(nx.toFixed(4)), Number(ny.toFixed(4))] },
    });
    setGtDirty(true);
  };

  const handleSaveGt = async () => {
    const fname = currentFilename();
    if (!fname) return;
    setGtNotice('Sauvegarde du Ground Truth...');
    try {
      const res = await fetch(`${API_BASE}/api/gt?filename=${encodeURIComponent(fname)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frames: userGtFrames() }),
      });
      if (!res.ok) throw new Error('Erreur sauvegarde GT');
      const data = await res.json();
      setGtDirty(false);
      setGtNotice(`✅ Sauvegardé (${data.frames_count} frames annotées) pour "${fname}"!`);
    } catch {
      setGtNotice('Erreur: impossible de sauvegarder le GT.');
    }
  };

  const handleRunBenchmarkAll = async () => {
    const fname = currentFilename();
    if (!fname) return;
    if (gtDirty()) await handleSaveGt();
    setIsBenchmarking(true);
    setGtNotice('⚡ Benchmark en cours sur tous les modèles OpenVINO...');
    try {
      const res = await fetch(`${API_BASE}/api/benchmark-all?filename=${encodeURIComponent(fname)}&force=${forceRecalc()}`, { method: 'POST' });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setLeaderboard(data.leaderboard || []);
      setLeaderboardHasGt(Boolean(data.has_user_gt));
      setGtNotice(
        data.has_user_gt
          ? `🏆 Benchmark terminé! Classement basé sur VOTRE Ground Truth (${data.leaderboard[0]?.gt_pts_total || 0} points).`
          : '✅ Benchmark Vitesse & Stabilité terminé!'
      );
    } catch (err) {
      setGtNotice(`Erreur benchmark: ${String(err)}`);
    } finally {
      setIsBenchmarking(false);
    }
  };

  const handleInspectRow = async (row: LeaderboardRow) => {
    setSelectedModel(row.model_id);
    setSchema(row.schema || 'native33');
    const tlRes = await fetch(row.analysis_url);
    const tlData = await tlRes.json();
    const tl: FrameEntry[] = tlData.timeline || [];
    setTimeline(tl);
    setFps(tlData.fps || 30);
    setSummary({ radar_ok_pct: row.radar_ok_pct, total_frames: tl.length });
    if (tl.length > 0) setCurFrame(tl[0]);
    setStatus(`Chargé depuis Benchmark: [${row.model_label}] (${row.avg_fps} FPS | Radar OK: ${row.radar_ok_pct}%)`);
    setActiveTab('studio');
  };

  const annotatedFrameList = () =>
    Object.keys(userGtFrames())
      .filter((k) => Object.keys(userGtFrames()[k] || {}).length > 0)
      .map(Number)
      .sort((a, b) => a - b);

  const totalGtPoints = () =>
    annotatedFrameList().reduce((acc, f) => acc + Object.keys(userGtFrames()[String(f)] || {}).length, 0);

  return (
    <div style={{ 'min-height': '100vh', background: '#0b1116', color: '#e6edf3', 'font-family': 'system-ui, -apple-system, sans-serif' }}>
      <div style={{ 'max-width': '1380px', margin: '0 auto', padding: '18px 22px' }}>
        {/* HEADER */}
        <div style={{ display: 'flex', 'justify-content': 'space-between', 'align-items': 'center', 'flex-wrap': 'wrap', gap: '12px', 'margin-bottom': '14px' }}>
          <div style={{ display: 'flex', 'align-items': 'center', gap: '14px', 'flex-wrap': 'wrap' }}>
            <h1 style={{ margin: 0, 'font-size': '22px', 'font-weight': 800, color: '#38bdf8' }}>
              PitchVision Studio <span style={{ 'font-size': '11px', color: '#fb923c', 'font-weight': 700, background: '#1c1917', padding: '2px 7px', 'border-radius': '999px', border: '1px solid #ea580c55' }}>RUST + SOLID</span>
            </h1>

            <div style={{ display: 'inline-flex', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '10px', padding: '3px' }}>
              <button onClick={() => setActiveTab('studio')} style={{ background: activeTab() === 'studio' ? '#0284c7' : 'transparent', color: activeTab() === 'studio' ? '#fff' : '#94a3b8', border: 'none', 'border-radius': '7px', padding: '6px 14px', 'font-size': '13px', 'font-weight': 700, cursor: 'pointer' }}>
                🎬 Studio & Radar 2D
              </button>
              <button onClick={() => { setActiveTab('testlab'); setTimeout(() => seekLabToFrame(curFrameIdx()), 60); }} style={{ background: activeTab() === 'testlab' ? '#db2777' : 'transparent', color: activeTab() === 'testlab' ? '#fff' : '#94a3b8', border: 'none', 'border-radius': '7px', padding: '6px 14px', 'font-size': '13px', 'font-weight': 700, cursor: 'pointer' }}>
                🧪 Test Lab (Mon Benchmark)
              </button>
              <button onClick={() => setActiveTab('dataset')} style={{ background: activeTab() === 'dataset' ? '#10b981' : 'transparent', color: activeTab() === 'dataset' ? '#fff' : '#94a3b8', border: 'none', 'border-radius': '7px', padding: '6px 14px', 'font-size': '13px', 'font-weight': 700, cursor: 'pointer' }}>
                🎯 Dataset Curator
              </button>
            </div>
          </div>

          <div style={{ display: 'flex', 'align-items': 'center', gap: '10px', 'flex-wrap': 'wrap' }}>
            <select value={selectedModel()} onChange={(e) => setSelectedModel(e.currentTarget.value)} style={{ background: '#131c26', color: '#e2e8f0', border: '1px solid #334155', 'border-radius': '8px', padding: '8px 12px', 'font-size': '13px', 'font-weight': 600 }}>
              <For each={models()} fallback={<option value="model_D">Model D (Default)</option>}>
                {(m) => <option value={m.id}>{m.label}</option>}
              </For>
            </select>

            <Show when={playerModels().length > 0}>
              <select value={selectedPlayerModel()} onChange={(e) => setSelectedPlayerModel(e.currentTarget.value)} style={{ background: '#131c26', color: '#67e8f9', border: '1px solid #0e7490', 'border-radius': '8px', padding: '8px 12px', 'font-size': '13px', 'font-weight': 600 }}>
                <For each={playerModels()}>{(pm) => <option value={pm.id}>{pm.label}</option>}</For>
                <option value="none">🚫 Sans Joueurs</option>
              </select>
            </Show>

            <button onClick={handleAnalyzeExisting} disabled={isAnalyzing() || !currentFilename()} style={{ background: isAnalyzing() ? '#334155' : '#0284c7', color: '#fff', border: 'none', 'border-radius': '8px', padding: '9px 16px', 'font-size': '13px', 'font-weight': 700, cursor: isAnalyzing() ? 'not-allowed' : 'pointer' }}>
              {isAnalyzing() ? '⏳ Analyse...' : '▶ Analyser'}
            </button>

            <label style={{ background: '#16a34a', color: '#fff', padding: '9px 14px', 'border-radius': '8px', cursor: 'pointer', 'font-weight': 600, 'font-size': '13px' }}>
              + Autre Vidéo
              <input type="file" accept=".webm,.mp4,.mkv,.mov,.avi,video/*" onChange={handleUpload} style={{ display: 'none' }} />
            </label>
          </div>
        </div>

        {/* STATUS BAR */}
        <div style={{ padding: '10px 14px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '8px', 'margin-bottom': '16px', 'font-size': '13px', color: '#cbd5e1', display: 'flex', 'justify-content': 'space-between', 'align-items': 'center', 'flex-wrap': 'wrap', gap: '10px' }}>
          <span>{status()}</span>
          <div style={{ display: 'flex', 'align-items': 'center', gap: '8px' }}>
            <span style={{ color: '#38bdf8', 'font-weight': 600, 'font-size': '12px' }}>📹 Vidéo:</span>
            <select value={currentFilename()} onChange={(e) => handleSelectLibraryVideo(e.currentTarget.value)} style={{ background: '#0b1116', color: '#e2e8f0', border: '1px solid #334155', 'border-radius': '6px', padding: '5px 10px', 'font-size': '12px', 'font-weight': 600, 'max-width': '340px' }}>
              <For each={availableVideos()}>{(v) => <option value={v.filename}>{v.filename} ({v.size_mb} MB • {v.source})</option>}</For>
              <Show when={currentFilename() && !availableVideos().some((v) => v.filename === currentFilename())}>
                <option value={currentFilename()}>{currentFilename()}</option>
              </Show>
            </select>
          </div>
        </div>

        {/* TAB 1: STUDIO & RADAR 2D */}
        <Show when={activeTab() === 'studio'}>
          <div style={{ display: 'flex', gap: '16px', 'margin-bottom': '12px', 'flex-wrap': 'wrap' }}>
            <label style={{ 'font-size': '13px', display: 'flex', 'align-items': 'center', gap: '6px', cursor: 'pointer' }}>
              <input type="checkbox" checked={showWireframe()} onChange={(e) => setShowWireframe(e.currentTarget.checked)} /> Grille FIFA
            </label>
            <label style={{ 'font-size': '13px', display: 'flex', 'align-items': 'center', gap: '6px', cursor: 'pointer' }}>
              <input type="checkbox" checked={showKeypoints()} onChange={(e) => setShowKeypoints(e.currentTarget.checked)} /> Keypoints
            </label>
            <label style={{ 'font-size': '13px', display: 'flex', 'align-items': 'center', gap: '6px', cursor: 'pointer', color: '#67e8f9' }}>
              <input type="checkbox" checked={showPlayers()} onChange={(e) => setShowPlayers(e.currentTarget.checked)} /> Joueurs (PVDet-A)
            </label>
            <label style={{ 'font-size': '13px', display: 'flex', 'align-items': 'center', gap: '6px', cursor: 'pointer', color: '#fca5a5' }}>
              <input type="checkbox" checked={showOutliers()} onChange={(e) => setShowOutliers(e.currentTarget.checked)} /> Outliers
            </label>
          </div>

          <div style={{ display: 'grid', 'grid-template-columns': '1.35fr 1fr', gap: '20px', 'align-items': 'start' }}>
            <div style={{ position: 'relative', 'border-radius': '12px', overflow: 'hidden', border: '1px solid #1e2d3d', background: '#000' }}>
              <Show when={videoUrl()} fallback={<div style={{ height: '380px', display: 'grid', 'place-items': 'center', color: '#64748b' }}>Video Match Preview</div>}>
                {(url) => (
                  <>
                    <video ref={videoEl} src={url()} controls style={{ width: '100%', display: 'block' }} />
                    <canvas ref={studioCanvasEl} style={{ position: 'absolute', top: 0, left: 0, 'pointer-events': 'none' }} />
                  </>
                )}
              </Show>
            </div>

            <div style={{ display: 'flex', 'flex-direction': 'column', gap: '14px' }}>
              <TacticalPitch2D
                fov={curFrame()?.fov || []}
                kpts2d={curFrame()?.kpts_2d || []}
                players={showPlayers() ? curFrame()?.players || [] : []}
                ball={curFrame()?.ball || null}
                status={curFrame()?.radar_status || 'N/A'}
                reprojPx={curFrame()?.reproj_px || 0}
              />

              <Show when={summary()}>
                {(s) => (
                  <div style={{ padding: '14px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '12px', 'font-size': '13px', display: 'grid', 'grid-template-columns': 'repeat(3, 1fr)', gap: '8px', color: '#cbd5e1' }}>
                    <div><strong>Radar OK:</strong> {s().radar_ok_pct}%</div>
                    <div><strong>Joueurs:</strong> {curFrame()?.players_img?.length ?? 0}</div>
                    <div><strong>Frame:</strong> {curFrame()?.frame ?? 0} / {s().total_frames}</div>
                    <Show when={lastMetrics()}>
                      {(lm) => (
                        <>
                          <div><strong>Vitesse:</strong> {lm().avgFps} FPS</div>
                          <div><strong>Latence:</strong> {lm().msPerFrame} ms</div>
                          <div><strong>Jitter:</strong> {lm().jitterPx} px</div>
                        </>
                      )}
                    </Show>
                  </div>
                )}
              </Show>

              <Show when={lastMetrics()?.timings}>
                {(t) => (
                  <div style={{ padding: '14px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '12px', 'font-size': '12px', color: '#cbd5e1' }}>
                    <div style={{ 'font-weight': 700, 'letter-spacing': '1px', color: '#94a3b8', 'text-transform': 'uppercase', 'margin-bottom': '8px' }}>
                      ⏱ Temps par étape (délai & FPS)
                    </div>
                    <table style={{ width: '100%', 'border-collapse': 'collapse' }}>
                      <thead>
                        <tr style={{ color: '#64748b', 'text-align': 'left' }}>
                          <th style={{ padding: '3px 4px' }}>Étape</th>
                          <th style={{ padding: '3px 4px' }}>ms/f</th>
                          <th style={{ padding: '3px 4px' }}>FPS</th>
                          <th style={{ padding: '3px 4px' }}>Latence</th>
                          <th style={{ padding: '3px 4px' }}>Durée</th>
                        </tr>
                      </thead>
                      <tbody>
                        <For each={[
                          ['🎞️ Décodage', t().decode?.ms_per_frame, t().decode?.fps, null, t().decode?.total_sec, '#94a3b8'],
                          ['📐 Keypoints', t().keypoints?.ms_per_frame, t().keypoints?.fps, t().keypoints?.latency_ms, t().keypoints?.span_sec, '#38bdf8'],
                          ['⚽ Joueurs', t().players?.ms_per_frame, t().players?.fps, t().players?.latency_ms, t().players?.span_sec, '#67e8f9'],
                          ['🧮 Post-proc', t().post_ms_per_frame, null, null, t().post_sec, '#a78bfa'],
                          ['✅ Total', t().total_ms_per_frame, lastMetrics()?.avgFps, null, t().total_sec, '#4ade80'],
                        ] as const}>
                          {([lbl, msf, fpsv, lat, dur, col]) => (
                            <tr style={{ 'border-top': '1px solid #1e293b' }}>
                              <td style={{ padding: '4px', color: col, 'font-weight': 700 }}>{lbl}</td>
                              <td style={{ padding: '4px' }}>{msf != null && msf > 0 ? `${msf} ms` : '—'}</td>
                              <td style={{ padding: '4px' }}>{fpsv != null && fpsv > 0 ? `${fpsv}` : '—'}</td>
                              <td style={{ padding: '4px' }}>{lat != null && lat > 0 ? `${lat} ms` : '—'}</td>
                              <td style={{ padding: '4px' }}>{dur != null && dur > 0 ? `${dur}s` : '—'}</td>
                            </tr>
                          )}
                        </For>
                      </tbody>
                    </table>
                  </div>
                )}
              </Show>
            </div>
          </div>
        </Show>

        {/* TAB 2: TEST LAB */}
        <Show when={activeTab() === 'testlab'}>
          <div style={{ display: 'flex', 'flex-direction': 'column', gap: '20px' }}>
            <div style={{ padding: '14px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '12px', display: 'flex', 'justify-content': 'space-between', 'align-items': 'center', 'flex-wrap': 'wrap', gap: '12px' }}>
              <div>
                <div style={{ 'font-weight': 700, 'font-size': '15px' }}>Mon Ground Truth pour "{currentFilename() || 'Aucune vidéo'}"</div>
                <div style={{ 'font-size': '12px', color: '#94a3b8' }}>{annotatedFrameList().length} frame(s) • {totalGtPoints()} point(s) GT</div>
              </div>
              <div style={{ display: 'flex', 'align-items': 'center', gap: '10px' }}>
                <label style={{ 'font-size': '12px', display: 'flex', 'align-items': 'center', gap: '5px' }}>
                  <input type="checkbox" checked={forceRecalc()} onChange={(e) => setForceRecalc(e.currentTarget.checked)} /> Forcer recalcul
                </label>
                <button onClick={handleSaveGt} disabled={!currentFilename()} style={{ background: gtDirty() ? '#db2777' : '#1e293b', color: '#fff', border: '1px solid #475569', 'border-radius': '8px', padding: '9px 14px', 'font-weight': 700, cursor: 'pointer' }}>
                  💾 Sauvegarder GT {gtDirty() ? '*' : ''}
                </button>
                <button onClick={handleRunBenchmarkAll} disabled={isBenchmarking() || !currentFilename()} style={{ background: isBenchmarking() ? '#334155' : 'linear-gradient(90deg, #0284c7, #7c3aed)', color: '#fff', border: 'none', 'border-radius': '8px', padding: '9px 16px', 'font-weight': 700, cursor: 'pointer' }}>
                  {isBenchmarking() ? '⏳ Benchmark...' : '⚡ Benchmark Tous les Modèles'}
                </button>
              </div>
            </div>

            <Show when={gtNotice()}>
              <div style={{ padding: '9px 14px', background: '#172030', border: '1px solid #334155', 'border-radius': '8px', 'font-size': '13px' }}>{gtNotice()}</div>
            </Show>

            <div style={{ display: 'grid', 'grid-template-columns': '1.5fr 1fr', gap: '18px', 'align-items': 'start' }}>
              <div>
                <div style={{ position: 'relative', 'border-radius': '12px', overflow: 'hidden', border: '1px solid #334155', background: '#000' }}>
                  <Show when={videoUrl()} fallback={<div style={{ height: '360px', display: 'grid', 'place-items': 'center', color: '#64748b' }}>Chargez une vidéo</div>}>
                    {(url) => (
                      <>
                        <video ref={labVideoEl} src={url()} muted playsinline onLoadedMetadata={() => seekLabToFrame(curFrameIdx())} onSeeked={drawLabCanvas} style={{ width: '100%', display: 'block' }} />
                        <canvas
                          ref={labCanvasEl}
                          onMouseDown={handleLabMouseDown}
                          onMouseMove={handleLabMouseMove}
                          onMouseUp={() => setDraggingKptId(null)}
                          onMouseLeave={() => setDraggingKptId(null)}
                          onContextMenu={(e) => e.preventDefault()}
                          style={{ position: 'absolute', top: 0, left: 0, cursor: draggingKptId() ? 'grabbing' : 'crosshair' }}
                        />
                      </>
                    )}
                  </Show>
                </div>
                <div style={{ 'margin-top': '10px', padding: '12px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '10px', display: 'flex', 'align-items': 'center', gap: '8px', 'flex-wrap': 'wrap' }}>
                  <button onClick={() => seekLabToFrame(curFrameIdx() - 10)} style={btnMini}>« -10</button>
                  <button onClick={() => seekLabToFrame(curFrameIdx() - 1)} style={btnMini}>‹ -1</button>
                  <span style={{ 'font-size': '13px', 'font-weight': 700, 'min-width': '115px', 'text-align': 'center', color: '#38bdf8' }}>Frame {curFrameIdx()} / {timeline().length || '?'}</span>
                  <button onClick={() => seekLabToFrame(curFrameIdx() + 1)} style={btnMini}>+1 ›</button>
                  <button onClick={() => seekLabToFrame(curFrameIdx() + 10)} style={btnMini}>+10 »</button>
                  <input type="range" min={1} max={Math.max(1, timeline().length || 200)} value={curFrameIdx()} onInput={(e) => seekLabToFrame(Number(e.currentTarget.value))} style={{ flex: 1, 'min-width': '140px' }} />
                </div>
              </div>

              <div style={{ display: 'flex', 'flex-direction': 'column', gap: '12px' }}>
                <div style={{ padding: '14px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '12px' }}>
                  <div style={{ 'font-weight': 700, 'font-size': '14px', 'margin-bottom': '8px', color: '#fbcfe8' }}>Outils d’Annotation (Frame {curFrameIdx()})</div>
                  <div style={{ display: 'flex', gap: '8px', 'margin-bottom': '10px' }}>
                    <button onClick={handleCopyPredsToGt} style={{ flex: 1, background: '#0f766e', color: '#fff', border: 'none', 'border-radius': '8px', padding: '8px 10px', 'font-size': '12px', 'font-weight': 700, cursor: 'pointer' }}>✨ Copier Prédictions</button>
                    <button onClick={handleClearFrameGt} style={{ background: '#7f1d1d', color: '#fecaca', border: 'none', 'border-radius': '8px', padding: '8px 10px', 'font-size': '12px', 'font-weight': 700, cursor: 'pointer' }}>🗑️ Vider</button>
                  </div>
                  <select value={selectedKptId()} onChange={(e) => setSelectedKptId(e.currentTarget.value)} style={{ width: '100%', background: '#0b1116', color: '#f8fafc', border: '1px solid #334155', 'border-radius': '8px', padding: '8px 10px', 'font-size': '12px', 'margin-bottom': '10px' }}>
                    <For each={Object.entries(KEYPOINT_LABELS_33)}>{([id, lbl]) => <option value={id}>{lbl}</option>}</For>
                  </select>
                  <label style={{ 'font-size': '12px', color: '#7dd3fc', display: 'flex', 'align-items': 'center', gap: '6px', 'margin-bottom': '10px' }}>
                    <input type="checkbox" checked={showPredsInLab()} onChange={(e) => setShowPredsInLab(e.currentTarget.checked)} /> Afficher prédictions (Cyan) + erreurs (Orange)
                  </label>
                  <div style={{ display: 'flex', 'flex-wrap': 'wrap', gap: '6px', 'max-height': '130px', 'overflow-y': 'auto' }}>
                    <For each={Object.keys(currentGtPoints()).sort((a, b) => Number(a) - Number(b))} fallback={<span style={{ 'font-size': '12px', color: '#64748b' }}>Aucun point GT</span>}>
                      {(kid) => (
                        <span onClick={() => setSelectedKptId(kid)} style={{ display: 'inline-flex', 'align-items': 'center', gap: '5px', background: selectedKptId() === kid ? '#be185d' : '#1e293b', color: '#f8fafc', padding: '3px 8px', 'border-radius': '999px', 'font-size': '11px', 'font-weight': 700, cursor: 'pointer' }}>
                          P{kid}
                          <button onClick={(e) => { e.stopPropagation(); handleRemoveSingleGt(kid); }} style={{ background: 'none', border: 'none', color: '#fda4af', cursor: 'pointer', padding: 0, 'font-weight': 800 }}>×</button>
                        </span>
                      )}
                    </For>
                  </div>
                </div>

                <div style={{ padding: '14px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '12px' }}>
                  <div style={{ 'font-weight': 700, 'font-size': '13px', 'margin-bottom': '8px' }}>Frames annotées ({annotatedFrameList().length})</div>
                  <div style={{ display: 'flex', 'flex-wrap': 'wrap', gap: '6px' }}>
                    <For each={annotatedFrameList()} fallback={<span style={{ 'font-size': '12px', color: '#64748b' }}>Aucune frame annotée</span>}>
                      {(fNum) => (
                        <button onClick={() => seekLabToFrame(fNum)} style={{ background: fNum === curFrameIdx() ? '#db2777' : '#1e293b', color: '#fff', border: '1px solid #334155', 'border-radius': '6px', padding: '4px 9px', 'font-size': '12px', cursor: 'pointer' }}>
                          F{fNum} ({Object.keys(userGtFrames()[String(fNum)] || {}).length} pts)
                        </button>
                      )}
                    </For>
                  </div>
                </div>
              </div>
            </div>

            <Show when={leaderboard().length > 0}>
              <div style={{ padding: '16px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '12px', 'overflow-x': 'auto' }}>
                <h2 style={{ margin: '0 0 12px 0', 'font-size': '16px', color: '#38bdf8' }}>
                  🏆 Classement Benchmark — {leaderboardHasGt() ? 'Jugé sur VOTRE Ground Truth' : 'Vitesse & Stabilité'}
                </h2>
                <table style={{ width: '100%', 'border-collapse': 'collapse', 'font-size': '13px' }}>
                  <thead>
                    <tr style={{ 'border-bottom': '1px solid #334155', color: '#94a3b8', 'text-align': 'left' }}>
                      <th style={thStyle}>#</th><th style={thStyle}>Modèle</th><th style={thStyle}>FPS</th><th style={thStyle}>Latence</th>
                      <th style={thStyle}>GT Err</th><th style={thStyle}>PCK@5</th><th style={thStyle}>PCK@10</th><th style={thStyle}>Recall</th>
                      <th style={thStyle}>Jitter</th><th style={thStyle}>Radar OK</th><th style={thStyle}>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    <For each={leaderboard()}>
                      {(row, idx) => (
                        <tr style={{ 'border-bottom': '1px solid #1e293b', background: idx() === 0 ? 'rgba(34, 197, 94, 0.08)' : 'transparent' }}>
                          <td style={{ ...tdStyle, 'font-weight': 800, color: idx() === 0 ? '#4ade80' : '#cbd5e1' }}>{idx() === 0 ? '🏆 #1' : `#${idx() + 1}`}</td>
                          <td style={{ ...tdStyle, 'font-weight': 700 }}>{row.model_label}</td>
                          <td style={{ ...tdStyle, color: '#38bdf8', 'font-weight': 700 }}>{row.avg_fps} FPS</td>
                          <td style={tdStyle}>{row.ms_per_frame} ms</td>
                          <td style={{ ...tdStyle, color: row.gt_mean_px != null ? '#f472b6' : '#64748b', 'font-weight': 800 }}>{row.gt_mean_px != null ? `${row.gt_mean_px} px` : '—'}</td>
                          <td style={tdStyle}>{row.gt_pck5_pct != null ? `${row.gt_pck5_pct}%` : '—'}</td>
                          <td style={tdStyle}>{row.gt_pck10_pct != null ? `${row.gt_pck10_pct}%` : '—'}</td>
                          <td style={tdStyle}>{row.gt_recall_pct != null ? `${row.gt_recall_pct}% (${row.gt_pts_matched}/${row.gt_pts_total})` : '—'}</td>
                          <td style={tdStyle}>{row.jitter_px} px</td>
                          <td style={tdStyle}>{row.radar_ok_pct}%</td>
                          <td style={tdStyle}><button onClick={() => handleInspectRow(row)} style={{ background: '#0284c7', color: '#fff', border: 'none', 'border-radius': '6px', padding: '4px 10px', 'font-size': '12px', cursor: 'pointer' }}>Voir</button></td>
                        </tr>
                      )}
                    </For>
                  </tbody>
                </table>
              </div>
            </Show>
          </div>
        </Show>

        {/* TAB 3: DATASET CURATOR */}
        <Show when={activeTab() === 'dataset'}>
          <DatasetCuratorTab labelsDict={KEYPOINT_LABELS_33} />
        </Show>
      </div>
    </div>
  );
}
