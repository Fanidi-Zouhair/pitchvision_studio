import { createEffect, createSignal, For, Show } from 'solid-js';
import type { JSX } from 'solid-js';
import { API_BASE, SKELETON_33 } from '../constants';
import type { DatasetItemDetail, DatasetListItem } from '../types';

interface Props {
  labelsDict: Record<string, string>;
}

const inputStyle: JSX.CSSProperties = {
  background: '#0b1116',
  color: '#e2e8f0',
  border: '1px solid #334155',
  'border-radius': '6px',
  padding: '5px 8px',
  'font-size': '12px',
};

const btnNav: JSX.CSSProperties = {
  background: '#1e293b',
  color: '#e2e8f0',
  border: '1px solid #334155',
  'border-radius': '6px',
  padding: '5px 10px',
  'font-size': '12px',
  'font-weight': 600,
  cursor: 'pointer',
};

const btnAction: JSX.CSSProperties = {
  border: 'none',
  'border-radius': '6px',
  padding: '6px 12px',
  'font-size': '12px',
  'font-weight': 700,
  cursor: 'pointer',
};

const btnMiniZoom: JSX.CSSProperties = {
  background: '#1e293b',
  color: '#f8fafc',
  border: '1px solid #334155',
  'border-radius': '4px',
  padding: '2px 7px',
  'font-size': '12px',
  'font-weight': 700,
  cursor: 'pointer',
};

const btnPreset = (active: boolean): JSX.CSSProperties => ({
  background: active ? '#0284c7' : '#1e293b',
  color: active ? '#fff' : '#cbd5e1',
  border: active ? '1px solid #38bdf8' : '1px solid #334155',
  'border-radius': '6px',
  padding: '4px 8px',
  'font-size': '11px',
  'font-weight': 600,
  cursor: 'pointer',
});

export default function DatasetCuratorTab(props: Props) {
  const [source, setSource] = createSignal('benchmark');
  const [items, setItems] = createSignal<DatasetListItem[]>([]);
  const [total, setTotal] = createSignal(0);
  const [page, setPage] = createSignal(1);
  const [totalPages, setTotalPages] = createSignal(1);

  const [minKpts, setMinKpts] = createSignal(0);
  const [maxKpts, setMaxKpts] = createSignal(33);
  const [searchQuery, setSearchQuery] = createSignal('');

  const [selectedIds, setSelectedIds] = createSignal<Set<string>>(new Set());
  const [selectedId, setSelectedId] = createSignal<string | null>(null);
  const [currentItem, setCurrentItem] = createSignal<DatasetItemDetail | null>(null);
  const [keypoints, setKeypoints] = createSignal<Record<string, [number, number]>>({});
  const [activeKptId, setActiveKptId] = createSignal('1');
  const [draggingKptId, setDraggingKptId] = createSignal<string | null>(null);

  const [zoomLevel, setZoomLevel] = createSignal(1.0);
  const [panOffset, setPanOffset] = createSignal({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = createSignal(false);
  let panStart = { x: 0, y: 0, ix: 0, iy: 0 };

  const [isSaving, setIsSaving] = createSignal(false);
  const [isDeleting, setIsDeleting] = createSignal(false);
  const [statusMsg, setStatusMsg] = createSignal('');
  const [dirty, setDirty] = createSignal(false);

  let canvasEl: HTMLCanvasElement | undefined;
  let imgEl: HTMLImageElement | undefined;

  const fetchList = async (p = page(), minK = minKpts(), maxK = maxKpts(), q = searchQuery(), src = source()) => {
    try {
      const url = `${API_BASE}/api/dataset/items?page=${p}&page_size=40&min_kpts=${minK}&max_kpts=${maxK}&search=${encodeURIComponent(q)}&source=${encodeURIComponent(src)}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      const newItems: DatasetListItem[] = data.items || [];
      setItems(newItems);
      setTotal(data.total || 0);
      setTotalPages(data.total_pages || 1);
      const cur = selectedId();
      if (!newItems.some((it) => it.id === cur)) {
        setSelectedId(newItems.length > 0 ? newItems[0].id : null);
      }
    } catch (err) {
      setStatusMsg(`Erreur chargement: ${String(err)}`);
    }
  };

  createEffect(() => {
    fetchList(page(), minKpts(), maxKpts(), searchQuery(), source());
  });

  createEffect(() => {
    const id = selectedId();
    const src = source();
    if (!id) return;
    let alive = true;
    fetch(`${API_BASE}/api/dataset/item/${encodeURIComponent(id)}?source=${encodeURIComponent(src)}`)
      .then((r) => r.json())
      .then((d: DatasetItemDetail) => {
        if (!alive) return;
        setCurrentItem(d);
        setKeypoints(d.keypoints || {});
        setDirty(false);
        setZoomLevel(1.0);
        setPanOffset({ x: 0, y: 0 });
        setStatusMsg(`Image chargée [${src.toUpperCase()}]: ${d.filename} (${Object.keys(d.keypoints || {}).length} keypoints)`);
      })
      .catch((err) => {
        if (alive) setStatusMsg(`Erreur: ${String(err)}`);
      });
    return () => {
      alive = false;
    };
  });

  const redrawCanvas = () => {
    if (!canvasEl || !imgEl || !imgEl.complete) return;
    const rect = imgEl.getBoundingClientRect();
    const cw = Math.round(rect.width);
    const ch = Math.round(rect.height);
    if (cw === 0 || ch === 0) return;
    if (canvasEl.width !== cw || canvasEl.height !== ch) {
      canvasEl.width = cw;
      canvasEl.height = ch;
    }
    const ctx = canvasEl.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, cw, ch);

    const kpts = keypoints();
    const z = zoomLevel();
    ctx.lineWidth = Math.max(1.5, 2 / z);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)';
    for (const [a, b] of SKELETON_33) {
      const pa = kpts[String(a)];
      const pb = kpts[String(b)];
      if (pa && pb) {
        ctx.beginPath();
        ctx.moveTo(pa[0] * cw, pa[1] * ch);
        ctx.lineTo(pb[0] * cw, pb[1] * ch);
        ctx.stroke();
      }
    }

    const rOuter = Math.max(4, (draggingKptId() ? 9 : 6) / Math.sqrt(z));
    const fontSize = Math.max(9, Math.round(11 / Math.sqrt(z)));
    ctx.font = `700 ${fontSize}px system-ui, monospace`;

    for (const [kStr, coords] of Object.entries(kpts)) {
      const x = coords[0] * cw;
      const y = coords[1] * ch;
      const isActive = kStr === activeKptId();
      ctx.beginPath();
      ctx.arc(x, y, rOuter, 0, Math.PI * 2);
      ctx.fillStyle = isActive ? 'rgba(244, 63, 94, 0.45)' : 'rgba(34, 197, 94, 0.38)';
      ctx.fill();
      ctx.strokeStyle = isActive ? '#f43f5e' : '#22c55e';
      ctx.lineWidth = Math.max(1.2, 2 / Math.sqrt(z));
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, y, Math.max(1.5, 2.5 / Math.sqrt(z)), 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.fillStyle = isActive ? '#fda4af' : '#86efac';
      ctx.fillText(`P${kStr}`, x + 6 / Math.sqrt(z), y - 4 / Math.sqrt(z));
    }
  };

  createEffect(() => {
    keypoints();
    activeKptId();
    draggingKptId();
    zoomLevel();
    redrawCanvas();
  });

  const getNormCoord = (e: MouseEvent) => {
    if (!canvasEl) return { nx: 0, ny: 0 };
    const rect = canvasEl.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
    return { nx: Number((x / rect.width).toFixed(4)), ny: Number((y / rect.height).toFixed(4)) };
  };

  const handleWheel = (e: WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.25 : 0.8;
    const next = Math.max(1.0, Math.min(5.0, Number((zoomLevel() * factor).toFixed(2))));
    setZoomLevel(next);
    if (next === 1.0) setPanOffset({ x: 0, y: 0 });
  };

  const handleMouseDown = (e: MouseEvent) => {
    e.preventDefault();
    if (e.button === 1 || (e.button === 0 && (e.shiftKey || e.altKey))) {
      setIsPanning(true);
      const p = panOffset();
      panStart = { x: e.clientX, y: e.clientY, ix: p.x, iy: p.y };
      return;
    }
    if (!canvasEl) return;
    const rect = canvasEl.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    let hitId: string | null = null;
    let bestDist = Math.max(12, 16 / Math.sqrt(zoomLevel()));
    for (const [kStr, coords] of Object.entries(keypoints())) {
      const d = Math.hypot(cx - coords[0] * rect.width, cy - coords[1] * rect.height);
      if (d < bestDist) {
        bestDist = d;
        hitId = kStr;
      }
    }
    if (e.button === 2) {
      if (hitId) {
        const next = { ...keypoints() };
        delete next[hitId];
        setKeypoints(next);
        setDirty(true);
        setStatusMsg(`Point P${hitId} supprimé.`);
      }
      return;
    }
    if (e.button === 0) {
      if (hitId) {
        setActiveKptId(hitId);
        setDraggingKptId(hitId);
      } else {
        const { nx, ny } = getNormCoord(e);
        setKeypoints({ ...keypoints(), [activeKptId()]: [nx, ny] });
        setDraggingKptId(activeKptId());
        setDirty(true);
        setStatusMsg(`Point P${activeKptId()} positionné à [${nx}, ${ny}].`);
      }
    }
  };

  const handleMouseMove = (e: MouseEvent) => {
    if (isPanning()) {
      setPanOffset({ x: panStart.ix + (e.clientX - panStart.x), y: panStart.iy + (e.clientY - panStart.y) });
      return;
    }
    const drag = draggingKptId();
    if (!drag) return;
    const { nx, ny } = getNormCoord(e);
    setKeypoints({ ...keypoints(), [drag]: [nx, ny] });
    setDirty(true);
  };

  const handleMouseUp = () => {
    setIsPanning(false);
    setDraggingKptId(null);
  };

  const switchSource = (next: string) => {
    if (source() !== next) {
      setSource(next);
      setPage(1);
      setSelectedIds(new Set<string>());
      setSelectedId(null);
      setCurrentItem(null);
    }
  };

  const toggleSelectOne = (id: string, e: Event) => {
    e.stopPropagation();
    const next = new Set(selectedIds());
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setSelectedIds(next);
  };

  const selectAllPage = () => {
    const next = new Set(selectedIds());
    items().forEach((it) => next.add(it.id));
    setSelectedIds(next);
  };

  const handleBatchDelete = async () => {
    const ids = Array.from(selectedIds());
    if (ids.length === 0) return;
    if (!window.confirm(`Supprimer ${ids.length} images sélectionnées de [${source().toUpperCase()}] ?`)) return;
    setIsDeleting(true);
    try {
      const res = await fetch(`${API_BASE}/api/dataset/batch-delete?source=${encodeURIComponent(source())}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ids }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setStatusMsg(`${data.deleted_count} images supprimées.`);
      setSelectedIds(new Set<string>());
      fetchList();
    } catch (err) {
      setStatusMsg(`Erreur suppression: ${String(err)}`);
    } finally {
      setIsDeleting(false);
    }
  };

  const handleSave = async () => {
    const id = selectedId();
    if (!id) return;
    setIsSaving(true);
    try {
      const res = await fetch(`${API_BASE}/api/dataset/item/${encodeURIComponent(id)}?source=${encodeURIComponent(source())}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ keypoints: keypoints() }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setDirty(false);
      setStatusMsg(`Modifications enregistrées (${data.kpts_count} points).`);
      setItems((prev) => prev.map((it) => (it.id === id ? { ...it, kpts_count: data.kpts_count } : it)));
    } catch (err) {
      setStatusMsg(`Erreur sauvegarde: ${String(err)}`);
    } finally {
      setIsSaving(false);
    }
  };

  const handleDeleteCurrent = async () => {
    const id = selectedId();
    if (!id) return;
    if (!window.confirm(`Supprimer l'image "${id}" de [${source().toUpperCase()}] ?`)) return;
    setIsDeleting(true);
    try {
      const res = await fetch(`${API_BASE}/api/dataset/item/${encodeURIComponent(id)}?source=${encodeURIComponent(source())}`, { method: 'DELETE' });
      if (!res.ok) throw new Error(await res.text());
      const nextList = items().filter((it) => it.id !== id);
      setItems(nextList);
      setTotal((t) => Math.max(0, t - 1));
      setSelectedId(nextList.length > 0 ? nextList[0].id : null);
      if (nextList.length === 0) setCurrentItem(null);
      setStatusMsg(`Image "${id}" supprimée.`);
    } catch (err) {
      setStatusMsg(`Erreur: ${String(err)}`);
    } finally {
      setIsDeleting(false);
    }
  };

  const handleNext = () => {
    const list = items();
    const idx = list.findIndex((it) => it.id === selectedId());
    if (idx >= 0 && idx < list.length - 1) setSelectedId(list[idx + 1].id);
    else if (page() < totalPages()) setPage((p) => p + 1);
  };

  const handlePrev = () => {
    const list = items();
    const idx = list.findIndex((it) => it.id === selectedId());
    if (idx > 0) setSelectedId(list[idx - 1].id);
    else if (page() > 1) setPage((p) => p - 1);
  };

  return (
    <div style={{ display: 'flex', 'flex-direction': 'column', gap: '14px' }}>
      <div style={{ display: 'flex', 'justify-content': 'space-between', 'align-items': 'center', 'flex-wrap': 'wrap', gap: '12px', padding: '12px 16px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '10px' }}>
        <div style={{ display: 'flex', 'align-items': 'center', gap: '12px', 'flex-wrap': 'wrap' }}>
          <div style={{ display: 'flex', gap: '6px', background: '#0f172a', padding: '4px 8px', 'border-radius': '8px', border: '1px solid #334155' }}>
            <For each={[['benchmark', '🏆 Benchmark GT', '#38bdf8'], ['hub2', '🧹 Data 2', '#f59e0b'], ['pc1', 'PC1', '#22c55e'], ['pc2', 'PC2', '#a78bfa']] as const}>
              {([id, lbl, col]) => (
                <button
                  onClick={() => switchSource(id)}
                  style={{
                    background: source() === id ? col : 'transparent',
                    color: source() === id ? '#0f172a' : '#94a3b8',
                    border: 'none',
                    'border-radius': '6px',
                    padding: '4px 10px',
                    'font-size': '12px',
                    'font-weight': 800,
                    cursor: 'pointer',
                  }}
                >
                  {lbl}
                </button>
              )}
            </For>
          </div>
          <span style={{ 'font-size': '14px', 'font-weight': 800, color: '#38bdf8' }}>
            📦 {total().toLocaleString()} images
          </span>
          <input
            type="text"
            placeholder="ex: Chelsea, Real..."
            value={searchQuery()}
            onInput={(e) => { setSearchQuery(e.currentTarget.value); setPage(1); }}
            style={inputStyle}
          />
          <div style={{ display: 'flex', 'align-items': 'center', gap: '6px' }}>
            <span style={{ 'font-size': '12px', color: '#94a3b8' }}>Points:</span>
            <input type="number" min="0" max="33" value={minKpts()} onInput={(e) => { setMinKpts(Math.max(0, parseInt(e.currentTarget.value, 10) || 0)); setPage(1); }} style={{ ...inputStyle, width: '48px', 'text-align': 'center' }} />
            <span style={{ color: '#64748b', 'font-size': '12px' }}>à</span>
            <input type="number" min="0" max="33" value={maxKpts()} onInput={(e) => { setMaxKpts(Math.min(33, parseInt(e.currentTarget.value, 10) || 33)); setPage(1); }} style={{ ...inputStyle, width: '48px', 'text-align': 'center' }} />
          </div>
          <div style={{ display: 'flex', gap: '6px' }}>
            <button onClick={() => { setMinKpts(0); setMaxKpts(5); setPage(1); }} style={btnPreset(minKpts() === 0 && maxKpts() === 5)}>&lt; 6 pts</button>
            <button onClick={() => { setMinKpts(6); setMaxKpts(14); setPage(1); }} style={btnPreset(minKpts() === 6 && maxKpts() === 14)}>6-14 pts</button>
            <button onClick={() => { setMinKpts(15); setMaxKpts(33); setPage(1); }} style={btnPreset(minKpts() === 15 && maxKpts() === 33)}>&gt; 14 pts</button>
            <button onClick={() => { setMinKpts(0); setMaxKpts(33); setSearchQuery(''); setPage(1); }} style={btnPreset(minKpts() === 0 && maxKpts() === 33 && !searchQuery())}>Tous</button>
          </div>
        </div>
        <div style={{ display: 'flex', 'align-items': 'center', gap: '8px' }}>
          <button onClick={selectAllPage} style={btnNav}>☑️ Tout cocher</button>
          <Show when={selectedIds().size > 0}>
            <button onClick={() => setSelectedIds(new Set<string>())} style={btnNav}>✖ ({selectedIds().size})</button>
            <button onClick={handleBatchDelete} disabled={isDeleting()} style={{ ...btnAction, background: '#ef4444', color: '#fff' }}>🗑️ Supprimer ({selectedIds().size})</button>
          </Show>
        </div>
      </div>

      <div style={{ display: 'flex', 'justify-content': 'space-between', 'align-items': 'center', 'flex-wrap': 'wrap', gap: '12px', padding: '8px 16px', background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '8px' }}>
        <div style={{ display: 'flex', 'align-items': 'center', gap: '8px' }}>
          <button onClick={handlePrev} style={btnNav}>◀ Précédente</button>
          <span style={{ 'font-size': '12px', color: '#94a3b8', 'font-weight': 600 }}>Page {page()} / {totalPages()}</span>
          <button onClick={handleNext} style={btnNav}>Suivante ▶</button>
          <div style={{ display: 'inline-flex', 'align-items': 'center', gap: '6px', 'margin-left': '12px', background: '#0b1116', padding: '3px 8px', 'border-radius': '6px', border: '1px solid #334155' }}>
            <span style={{ 'font-size': '12px', 'font-weight': 700, color: '#38bdf8' }}>Zoom:</span>
            <button onClick={() => setZoomLevel((z) => Math.min(5.0, Number((z + 0.25).toFixed(2))))} style={btnMiniZoom}>+</button>
            <span style={{ 'font-size': '11px', 'font-weight': 700, 'min-width': '38px', 'text-align': 'center' }}>{Math.round(zoomLevel() * 100)}%</span>
            <button onClick={() => setZoomLevel((z) => Math.max(1.0, Number((z - 0.25).toFixed(2))))} style={btnMiniZoom}>-</button>
            <button onClick={() => { setZoomLevel(1.0); setPanOffset({ x: 0, y: 0 }); }} style={btnMiniZoom}>Reset</button>
          </div>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <button onClick={handleSave} disabled={isSaving() || !dirty()} style={{ ...btnAction, background: dirty() ? '#16a34a' : '#334155', color: '#fff' }}>
            {isSaving() ? 'Sauvegarde...' : '💾 Sauvegarder'}
          </button>
          <button onClick={handleDeleteCurrent} disabled={isDeleting() || !selectedId()} style={{ ...btnAction, background: '#dc2626', color: '#fff' }}>
            🗑️ Supprimer
          </button>
        </div>
      </div>

      <div style={{ display: 'grid', 'grid-template-columns': '320px 1fr 260px', gap: '14px', 'min-height': '640px' }}>
        <div style={{ background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '10px', padding: '10px', 'max-height': '720px', 'overflow-y': 'auto' }}>
          <div style={{ 'font-size': '12px', 'font-weight': 700, color: '#94a3b8', 'margin-bottom': '8px' }}>
            Galerie ({items().length} affichées)
          </div>
          <div style={{ display: 'grid', 'grid-template-columns': '1fr 1fr', gap: '8px' }}>
            <For each={items()}>
              {(it) => {
                const isSel = () => it.id === selectedId();
                const isChecked = () => selectedIds().has(it.id);
                return (
                  <div
                    onClick={() => setSelectedId(it.id)}
                    style={{
                      cursor: 'pointer',
                      'border-radius': '6px',
                      overflow: 'hidden',
                      border: isChecked() ? '2.5px solid #ef4444' : isSel() ? '2px solid #38bdf8' : '1px solid #1e293b',
                      background: '#0b1116',
                      position: 'relative',
                    }}
                  >
                    <img src={it.image_url} alt={it.filename} loading="lazy" style={{ width: '100%', height: '80px', 'object-fit': 'cover', display: 'block' }} />
                    <input
                      type="checkbox"
                      checked={isChecked()}
                      onChange={(e) => toggleSelectOne(it.id, e)}
                      style={{ position: 'absolute', top: '4px', left: '4px', width: '16px', height: '16px', cursor: 'pointer', 'accent-color': '#ef4444' }}
                    />
                    <div style={{ position: 'absolute', bottom: 0, left: 0, right: 0, background: 'rgba(0,0,0,0.75)', 'font-size': '10px', 'font-weight': 700, color: it.kpts_count >= 10 ? '#4ade80' : it.kpts_count >= 6 ? '#facc15' : '#f87171', padding: '2px 4px' }}>
                      {it.kpts_count} pts
                    </div>
                  </div>
                );
              }}
            </For>
          </div>
        </div>

        <div style={{ background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '10px', padding: '12px', display: 'flex', 'flex-direction': 'column' }}>
          <div style={{ display: 'flex', 'justify-content': 'space-between', 'margin-bottom': '8px', 'font-size': '13px' }}>
            <strong>{currentItem()?.filename || 'Aucune image'}</strong>
            <span style={{ color: dirty() ? '#facc15' : '#4ade80', 'font-weight': 600 }}>{dirty() ? '● Non sauvegardé' : '✓ Synchronisé'}</span>
          </div>
          <div
            onWheel={handleWheel}
            style={{ position: 'relative', width: '100%', flex: 1, background: '#000', 'border-radius': '8px', overflow: 'hidden', display: 'flex', 'align-items': 'center', 'justify-content': 'center' }}
          >
            <Show when={currentItem()?.image_url} fallback={<div style={{ color: '#64748b' }}>Sélectionnez une image</div>}>
              {(url) => (
                <div style={{ position: 'relative', transform: `translate(${panOffset().x}px, ${panOffset().y}px) scale(${zoomLevel()})`, 'transform-origin': 'center center' }}>
                  <img ref={imgEl} src={url()} alt={currentItem()?.filename} onLoad={redrawCanvas} draggable={false} style={{ width: '100%', height: 'auto', 'max-height': '640px', display: 'block', 'user-select': 'none' }} />
                  <canvas
                    ref={canvasEl}
                    onMouseDown={handleMouseDown}
                    onMouseMove={handleMouseMove}
                    onMouseUp={handleMouseUp}
                    onContextMenu={(e) => e.preventDefault()}
                    style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', cursor: draggingKptId() || isPanning() ? 'grabbing' : 'crosshair' }}
                  />
                </div>
              )}
            </Show>
          </div>
          <div style={{ 'margin-top': '8px', 'font-size': '11px', color: '#94a3b8', display: 'flex', 'justify-content': 'space-between' }}>
            <span>Molette: Zoom | Shift+Glisser: Pan | Clic gauche: Placer/Drag | Clic droit: Supprimer</span>
            <span style={{ color: '#cbd5e1' }}>{statusMsg()}</span>
          </div>
        </div>

        <div style={{ background: '#131c26', border: '1px solid #1e2d3d', 'border-radius': '10px', padding: '10px', 'max-height': '720px', 'overflow-y': 'auto' }}>
          <div style={{ 'font-size': '12px', 'font-weight': 700, color: '#94a3b8', 'margin-bottom': '8px' }}>Palette P1..P33</div>
          <div style={{ display: 'flex', 'flex-direction': 'column', gap: '4px' }}>
            <For each={Object.entries(props.labelsDict)}>
              {([id, lbl]) => {
                const exists = () => Boolean(keypoints()[id]);
                const active = () => activeKptId() === id;
                return (
                  <button
                    onClick={() => setActiveKptId(id)}
                    style={{
                      'text-align': 'left',
                      background: active() ? '#be185d' : exists() ? '#0f2f24' : '#0b1116',
                      color: active() ? '#fff' : exists() ? '#86efac' : '#94a3b8',
                      border: active() ? '1px solid #f472b6' : '1px solid #1e293b',
                      'border-radius': '5px',
                      padding: '4px 8px',
                      'font-size': '11px',
                      cursor: 'pointer',
                    }}
                  >
                    {exists() ? '● ' : '○ '}{lbl}
                  </button>
                );
              }}
            </For>
          </div>
        </div>
      </div>
    </div>
  );
}
