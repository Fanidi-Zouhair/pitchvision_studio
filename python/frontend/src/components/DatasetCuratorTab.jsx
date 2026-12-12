import React, { useState, useEffect, useRef, useCallback } from 'react'

const API_BASE = 'http://127.0.0.1:8000'

const SKELETON_33 = [
  [1, 2], [2, 8], [8, 7], [7, 5], [5, 6],
  [2, 3], [3, 4], [4, 5],
  [8, 9], [9, 10], [10, 7],
  [27, 31], [31, 28],
  [11, 12], [12, 33], [33, 14], [14, 16],
  [12, 13], [13, 14], [14, 15], [15, 12],
  [1, 11], [11, 22], [6, 16], [16, 17],
  [22, 21], [21, 24], [24, 26], [26, 18], [18, 17],
  [21, 20], [20, 19], [19, 18],
  [24, 23], [23, 25], [25, 26],
  [30, 32], [32, 29],
]

export default function DatasetCuratorTab({ labelsDict }) {
  const [source, setSource] = useState('benchmark') // Default to Benchmark GT for quick verification
  const [items, setItems] = useState([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [totalPages, setTotalPages] = useState(1)

  // Advanced Filters
  const [minKpts, setMinKpts] = useState(0)
  const [maxKpts, setMaxKpts] = useState(33)
  const [searchQuery, setSearchQuery] = useState('')

  // Multi-Selection state
  const [selectedIds, setSelectedIds] = useState(new Set())
  const [selectedId, setSelectedId] = useState(null)
  const [currentItem, setCurrentItem] = useState(null)
  const [keypoints, setKeypoints] = useState({})
  const [activeKptId, setActiveKptId] = useState('1')
  const [draggingKptId, setDraggingKptId] = useState(null)

  // Zoom & Pan State
  const [zoomLevel, setZoomLevel] = useState(1.0)
  const [panOffset, setPanOffset] = useState({ x: 0, y: 0 })
  const [isPanning, setIsPanning] = useState(false)
  const panStartRef = useRef({ x: 0, y: 0, initialPan: { x: 0, y: 0 } })

  const [isSaving, setIsSaving] = useState(false)
  const [isDeleting, setIsDeleting] = useState(false)
  const [statusMsg, setStatusMsg] = useState('')
  const [dirty, setDirty] = useState(false)

  const canvasRef = useRef(null)
  const imgRef = useRef(null)
  const containerRef = useRef(null)

  // Fetch list of items with custom min/max keypoints & search query
  const fetchList = useCallback(async (p = 1, minK = minKpts, maxK = maxKpts, q = searchQuery, src = source) => {
    try {
      const url = `${API_BASE}/api/dataset/items?page=${p}&page_size=40&min_kpts=${minK}&max_kpts=${maxK}&search=${encodeURIComponent(q)}&source=${encodeURIComponent(src)}`
      const res = await fetch(url)
      if (!res.ok) throw new Error(await res.text())
      const data = await res.json()
      const newItems = data.items || []
      setItems(newItems)
      setTotal(data.total || 0)
      setTotalPages(data.total_pages || 1)

      // Ensure a valid selectedId within the new page's items
      setSelectedId((prev) => {
        if (newItems.some((it) => it.id === prev)) {
          return prev
        }
        return newItems.length > 0 ? newItems[0].id : null
      })
    } catch (err) {
      setStatusMsg(`Erreur chargement: ${err.message}`)
    }
  }, [minKpts, maxKpts, searchQuery, source])

  useEffect(() => {
    fetchList(page, minKpts, maxKpts, searchQuery, source)
  }, [page, minKpts, maxKpts, searchQuery, source, fetchList])

  // Fetch single item details when selectedId changes
  useEffect(() => {
    if (!selectedId) return
    let active = true
    fetch(`${API_BASE}/api/dataset/item/${encodeURIComponent(selectedId)}?source=${encodeURIComponent(source)}`)
      .then((r) => r.json())
      .then((d) => {
        if (!active) return
        setCurrentItem(d)
        setKeypoints(d.keypoints || {})
        setDirty(false)
        // Reset zoom & pan on image change
        setZoomLevel(1.0)
        setPanOffset({ x: 0, y: 0 })
        setStatusMsg(`Image chargée [${source.toUpperCase()}]: ${d.filename} (${Object.keys(d.keypoints || {}).length} keypoints)`)
      })
      .catch((err) => {
        if (active) setStatusMsg(`Erreur: ${err.message}`)
      })
    return () => { active = false }
  }, [selectedId, source])

  // Canvas redraw
  const redrawCanvas = useCallback(() => {
    const canvas = canvasRef.current
    const img = imgRef.current
    if (!canvas || !img || !img.complete) return
    const rect = img.getBoundingClientRect()
    const cw = Math.round(rect.width)
    const ch = Math.round(rect.height)
    if (cw === 0 || ch === 0) return

    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw
      canvas.height = ch
    }

    const ctx = canvas.getContext('2d')
    ctx.clearRect(0, 0, cw, ch)

    // Skeleton Lines
    ctx.lineWidth = Math.max(1.5, 2 / zoomLevel)
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)'
    for (const [a, b] of SKELETON_33) {
      const ptA = keypoints[a]
      const ptB = keypoints[b]
      if (ptA && ptB) {
        ctx.beginPath()
        ctx.moveTo(ptA[0] * cw, ptA[1] * ch)
        ctx.lineTo(ptB[0] * cw, ptB[1] * ch)
        ctx.stroke()
      }
    }

    // Dots + Labels (scaled for zoom so they never get huge)
    const rOuter = Math.max(4, (draggingKptId ? 9 : 6) / Math.sqrt(zoomLevel))
    const fontSize = Math.max(9, Math.round(11 / Math.sqrt(zoomLevel)))
    ctx.font = `700 ${fontSize}px system-ui, monospace`

    for (const [kStr, coords] of Object.entries(keypoints)) {
      const kid = parseInt(kStr, 10)
      const x = coords[0] * cw
      const y = coords[1] * ch
      const isActive = String(kid) === String(activeKptId)

      ctx.beginPath()
      ctx.arc(x, y, rOuter, 0, Math.PI * 2)
      ctx.fillStyle = isActive ? 'rgba(244, 63, 94, 0.45)' : 'rgba(34, 197, 94, 0.38)'
      ctx.fill()
      ctx.strokeStyle = isActive ? '#f43f5e' : '#22c55e'
      ctx.lineWidth = Math.max(1.2, 2 / Math.sqrt(zoomLevel))
      ctx.stroke()

      ctx.beginPath()
      ctx.arc(x, y, Math.max(1.5, 2.5 / Math.sqrt(zoomLevel)), 0, Math.PI * 2)
      ctx.fillStyle = '#ffffff'
      ctx.fill()

      ctx.fillStyle = isActive ? '#fda4af' : '#86efac'
      ctx.fillText(`P${kid}`, x + 6 / Math.sqrt(zoomLevel), y - 4 / Math.sqrt(zoomLevel))
    }
  }, [keypoints, activeKptId, draggingKptId, zoomLevel])

  useEffect(() => {
    redrawCanvas()
  }, [redrawCanvas])

  const getNormCoord = (e) => {
    const canvas = canvasRef.current
    if (!canvas) return { nx: 0, ny: 0 }
    const rect = canvas.getBoundingClientRect()
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left))
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top))
    return {
      nx: Number((x / rect.width).toFixed(4)),
      ny: Number((y / rect.height).toFixed(4)),
    }
  }

  // Mouse wheel zoom in / out
  const handleWheel = (e) => {
    e.preventDefault()
    const zoomFactor = e.deltaY < 0 ? 1.25 : 0.8
    setZoomLevel((prev) => {
      const next = Math.max(1.0, Math.min(5.0, Number((prev * zoomFactor).toFixed(2))))
      if (next === 1.0) setPanOffset({ x: 0, y: 0 })
      return next
    })
  }

  const handleMouseDown = (e) => {
    e.preventDefault()

    // Middle Click (Scroll Wheel Click) OR Space/Shift Drag: Pan Image
    if (e.button === 1 || (e.button === 0 && (e.shiftKey || e.altKey))) {
      setIsPanning(true)
      panStartRef.current = { x: e.clientX, y: e.clientY, initialPan: { ...panOffset } }
      return
    }

    const canvas = canvasRef.current
    if (!canvas) return
    const rect = canvas.getBoundingClientRect()
    const clickX = e.clientX - rect.left
    const clickY = e.clientY - rect.top

    // Dynamic hit distance taking zoom into account
    let hitId = null
    let bestDist = Math.max(12, 16 / Math.sqrt(zoomLevel))
    for (const [kStr, coords] of Object.entries(keypoints)) {
      const px = coords[0] * rect.width
      const py = coords[1] * rect.height
      const dist = Math.hypot(clickX - px, clickY - py)
      if (dist < bestDist) {
        bestDist = dist
        hitId = kStr
      }
    }

    // Right-Click: delete point
    if (e.button === 2) {
      if (hitId) {
        setKeypoints((prev) => {
          const next = { ...prev }
          delete next[hitId]
          return next
        })
        setDirty(true)
        setStatusMsg(`Point P${hitId} supprimé.`)
      }
      return
    }

    // Left-Click: select or drag point, or place active point
    if (e.button === 0) {
      if (hitId) {
        setActiveKptId(hitId)
        setDraggingKptId(hitId)
      } else {
        const { nx, ny } = getNormCoord(e)
        setKeypoints((prev) => ({
          ...prev,
          [activeKptId]: [nx, ny],
        }))
        setDraggingKptId(activeKptId)
        setDirty(true)
        setStatusMsg(`Point P${activeKptId} positionné à [${nx}, ${ny}].`)
      }
    }
  }

  const handleMouseMove = (e) => {
    if (isPanning) {
      const dx = e.clientX - panStartRef.current.x
      const dy = e.clientY - panStartRef.current.y
      setPanOffset({
        x: panStartRef.current.initialPan.x + dx,
        y: panStartRef.current.initialPan.y + dy,
      })
      return
    }

    if (!draggingKptId) return
    const { nx, ny } = getNormCoord(e)
    setKeypoints((prev) => ({
      ...prev,
      [draggingKptId]: [nx, ny],
    }))
    setDirty(true)
  }

  const handleMouseUp = () => {
    if (isPanning) setIsPanning(false)
    if (draggingKptId) setDraggingKptId(null)
  }

  // Reset zoom & pan
  const handleResetZoom = () => {
    setZoomLevel(1.0)
    setPanOffset({ x: 0, y: 0 })
  }

  // Multi-Selection toggles
  const toggleSelectOne = (id, e) => {
    e.stopPropagation()
    setSelectedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const selectAllCurrentPage = () => {
    setSelectedIds((prev) => {
      const next = new Set(prev)
      items.forEach((it) => next.add(it.id))
      return next
    })
  }

  const deselectAll = () => {
    setSelectedIds(new Set())
  }

  // Batch delete selected images
  const handleBatchDelete = async () => {
    if (selectedIds.size === 0) return
    if (!window.confirm(`⚠️ Voulez-vous vraiment SUPPRIMER ${selectedIds.size} images sélectionnées de [${source.toUpperCase()}] du disque ?`)) {
      return
    }
    setIsDeleting(true)
    setStatusMsg(`Suppression de ${selectedIds.size} images de [${source.toUpperCase()}]...`)
    try {
      const res = await fetch(`${API_BASE}/api/dataset/batch-delete?source=${encodeURIComponent(source)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ids: Array.from(selectedIds) }),
      })
      if (!res.ok) throw new Error(await res.text())
      const data = await res.json()
      setStatusMsg(`🗑️ ${data.deleted_count} images supprimées de [${source.toUpperCase()}] avec succès!`)
      setSelectedIds(new Set())
      fetchList(page, minKpts, maxKpts, searchQuery, source)
    } catch (err) {
      setStatusMsg(`Erreur suppression groupée: ${err.message}`)
    } finally {
      setIsDeleting(false)
    }
  }

  // Save changes
  const handleSave = async () => {
    if (!selectedId) return
    setIsSaving(true)
    setStatusMsg(`Sauvegarde de "${selectedId}" dans [${source.toUpperCase()}]...`)
    try {
      const res = await fetch(`${API_BASE}/api/dataset/item/${encodeURIComponent(selectedId)}?source=${encodeURIComponent(source)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ keypoints }),
      })
      if (!res.ok) throw new Error(await res.text())
      const data = await res.json()
      setDirty(false)
      setStatusMsg(`✅ Modifications enregistrées! (${data.kpts_count} points).`)
      setItems((prev) =>
        prev.map((it) => (it.id === selectedId ? { ...it, kpts_count: data.kpts_count } : it))
      )
    } catch (err) {
      setStatusMsg(`Erreur sauvegarde: ${err.message}`)
    } finally {
      setIsSaving(false)
    }
  }

  // Delete current single image
  const handleDeleteCurrent = async () => {
    if (!selectedId) return
    if (!window.confirm(`Supprimer l'image "${selectedId}" de [${source.toUpperCase()}] ?`)) return
    setIsDeleting(true)
    try {
      const res = await fetch(`${API_BASE}/api/dataset/item/${encodeURIComponent(selectedId)}?source=${encodeURIComponent(source)}`, { method: 'DELETE' })
      if (!res.ok) throw new Error(await res.text())
      setStatusMsg(`🗑️ Image "${selectedId}" supprimée de [${source.toUpperCase()}].`)
      const nextList = items.filter((it) => it.id !== selectedId)
      setItems(nextList)
      setTotal((t) => Math.max(0, t - 1))
      if (nextList.length > 0) setSelectedId(nextList[0].id)
      else {
        setSelectedId(null)
        setCurrentItem(null)
      }
    } catch (err) {
      setStatusMsg(`Erreur: ${err.message}`)
    } finally {
      setIsDeleting(false)
    }
  }

  const handleNext = () => {
    const idx = items.findIndex((it) => it.id === selectedId)
    if (idx >= 0 && idx < items.length - 1) {
      setSelectedId(items[idx + 1].id)
    } else if (page < totalPages) {
      setPage((p) => p + 1)
    }
  }

  const handlePrev = () => {
    const idx = items.findIndex((it) => it.id === selectedId)
    if (idx > 0) {
      setSelectedId(items[idx - 1].id)
    } else if (page > 1) {
      setPage((p) => p - 1)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* ================= BARRE DE RECHERCHE ET FILTRES FLEXIBLES ================= */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 12,
          padding: '12px 16px',
          background: '#131c26',
          border: '1px solid #1e2d3d',
          borderRadius: 10,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, background: '#0f172a', padding: '4px 8px', borderRadius: 8, border: '1px solid #334155' }}>
            <button
              onClick={() => {
                if (source !== 'benchmark') {
                  setSource('benchmark')
                  setPage(1)
                  setSelectedIds(new Set())
                  setSelectedId(null)
                  setCurrentItem(null)
                }
              }}
              style={{
                background: source === 'benchmark' ? '#38bdf8' : 'transparent',
                color: source === 'benchmark' ? '#0f172a' : '#94a3b8',
                border: 'none',
                borderRadius: 6,
                padding: '4px 10px',
                fontSize: 12,
                fontWeight: 800,
                cursor: 'pointer',
              }}
            >
              🏆 Benchmark GT
            </button>
            <button
              onClick={() => {
                if (source !== 'hub2') {
                  setSource('hub2')
                  setPage(1)
                  setSelectedIds(new Set())
                  setSelectedId(null)
                  setCurrentItem(null)
                }
              }}
              style={{
                background: source === 'hub2' ? '#f59e0b' : 'transparent',
                color: source === 'hub2' ? '#0f172a' : '#94a3b8',
                border: 'none',
                borderRadius: 6,
                padding: '4px 10px',
                fontSize: 12,
                fontWeight: 800,
                cursor: 'pointer',
              }}
            >
              🧹 Data 2
            </button>
          </div>

          <span style={{ fontSize: 14, fontWeight: 800, color: '#38bdf8' }}>
            📦 {total.toLocaleString()} images
          </span>

          {/* Quick Search By Name/Match */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ fontSize: 12, color: '#94a3b8' }}>🔍 Match:</span>
            <input
              type="text"
              placeholder="ex: Chelsea, Real..."
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value)
                setPage(1)
              }}
              style={inputStyle}
            />
          </div>

          {/* Freedom Min & Max Keypoint Range Filters */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ fontSize: 12, color: '#94a3b8' }}>Points :</span>
            <input
              type="number"
              min="0"
              max="33"
              value={minKpts}
              onChange={(e) => {
                setMinKpts(Math.max(0, parseInt(e.target.value, 10) || 0))
                setPage(1)
              }}
              style={{ ...inputStyle, width: 48, textAlign: 'center' }}
            />
            <span style={{ color: '#64748b', fontSize: 12 }}>à</span>
            <input
              type="number"
              min="0"
              max="33"
              value={maxKpts}
              onChange={(e) => {
                setMaxKpts(Math.min(33, parseInt(e.target.value, 10) || 33))
                setPage(1)
              }}
              style={{ ...inputStyle, width: 48, textAlign: 'center' }}
            />
          </div>

          {/* Quick Presets */}
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              onClick={() => { setMinKpts(0); setMaxKpts(5); setPage(1) }}
              style={btnPreset(minKpts === 0 && maxKpts === 5)}
            >
              ⚠️ &lt; 6 pts (À trier)
            </button>
            <button
              onClick={() => { setMinKpts(6); setMaxKpts(14); setPage(1) }}
              style={btnPreset(minKpts === 6 && maxKpts === 14)}
            >
              ⚖️ 6-14 pts (Moyen)
            </button>
            <button
              onClick={() => { setMinKpts(15); setMaxKpts(33); setPage(1) }}
              style={btnPreset(minKpts === 15 && maxKpts === 33)}
            >
              ⭐ &gt; 14 pts (Top)
            </button>
            <button
              onClick={() => { setMinKpts(0); setMaxKpts(33); setSearchQuery(''); setPage(1) }}
              style={btnPreset(minKpts === 0 && maxKpts === 33 && !searchQuery)}
            >
              🔄 Tous
            </button>
          </div>
        </div>

        {/* Multi-Selection Actions Bar */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <button onClick={selectAllCurrentPage} style={btnNav}>
            ☑️ Tout cocher (page)
          </button>
          {selectedIds.size > 0 && (
            <>
              <button onClick={deselectAll} style={btnNav}>
                ✖ Annuler ({selectedIds.size})
              </button>
              <button
                onClick={handleBatchDelete}
                disabled={isDeleting}
                style={{ ...btnAction, background: '#ef4444', color: '#fff' }}
              >
                🗑️ Supprimer la sélection ({selectedIds.size})
              </button>
            </>
          )}
        </div>
      </div>

      {/* ================= SECOND BAR: NAVIGATION & ACTIONS ================= */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 12,
          padding: '8px 16px',
          background: '#131c26',
          border: '1px solid #1e2d3d',
          borderRadius: 8,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button onClick={handlePrev} style={btnNav}>
            ◀ Précédente
          </button>
          <span style={{ fontSize: 12, color: '#94a3b8', fontWeight: 600 }}>
            Page {page} / {totalPages}
          </span>
          <button onClick={handleNext} style={btnNav}>
            Suivante ▶
          </button>

          {/* ZOOM & PAN CONTROLS */}
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, marginLeft: 16, background: '#0b1116', padding: '3px 8px', borderRadius: 6, border: '1px solid #334155' }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: '#38bdf8' }}>🔍 Zoom:</span>
            <button onClick={() => setZoomLevel((z) => Math.min(5.0, Number((z + 0.25).toFixed(2))))} style={btnMiniZoom}>+</button>
            <span style={{ fontSize: 11, fontWeight: 700, minWidth: 38, textAlign: 'center', color: '#f1f5f9' }}>{Math.round(zoomLevel * 100)}%</span>
            <button onClick={() => setZoomLevel((z) => Math.max(1.0, Number((z - 0.25).toFixed(2))))} style={btnMiniZoom}>-</button>
            <button onClick={handleResetZoom} style={{ ...btnMiniZoom, fontSize: 10, padding: '2px 6px' }}>Reset</button>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            onClick={handleSave}
            disabled={isSaving || !dirty}
            style={{
              ...btnAction,
              background: dirty ? '#16a34a' : '#334155',
              color: '#fff',
              cursor: dirty ? 'pointer' : 'default',
            }}
          >
            {isSaving ? '⏳ Sauvegarde...' : '💾 Sauvegarder (S)'}
          </button>
          <button
            onClick={handleDeleteCurrent}
            disabled={isDeleting || !selectedId}
            style={{ ...btnAction, background: '#dc2626', color: '#fff' }}
          >
            🗑️ Supprimer cette image
          </button>
        </div>
      </div>

      {/* ================= MAIN CURATOR WORKSPACE ================= */}
      <div style={{ display: 'grid', gridTemplateColumns: '320px 1fr 280px', gap: 14, minHeight: 680 }}>
        {/* Left: Thumbnail Grid with Multi-select Checkboxes */}
        <div
          style={{
            background: '#131c26',
            border: '1px solid #1e2d3d',
            borderRadius: 10,
            padding: 10,
            maxHeight: 740,
            overflowY: 'auto',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: '#94a3b8' }}>
              Galerie ({items.length} affichées) :
            </span>
            {selectedIds.size > 0 && (
              <span style={{ fontSize: 11, fontWeight: 700, color: '#38bdf8' }}>
                {selectedIds.size} sélectionné(s)
              </span>
            )}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            {items.map((it) => {
              const isSel = it.id === selectedId
              const isChecked = selectedIds.has(it.id)
              return (
                <div
                  key={it.id}
                  onClick={() => setSelectedId(it.id)}
                  style={{
                    cursor: 'pointer',
                    borderRadius: 6,
                    overflow: 'hidden',
                    border: isChecked ? '2.5px solid #ef4444' : isSel ? '2px solid #38bdf8' : '1px solid #1e293b',
                    background: '#0b1116',
                    position: 'relative',
                  }}
                >
                  <img
                    src={it.image_url}
                    alt={it.filename}
                    loading="lazy"
                    style={{ width: '100%', height: 80, objectFit: 'cover', display: 'block' }}
                  />

                  {/* Multi-Select Checkbox overlay */}
                  <input
                    type="checkbox"
                    checked={isChecked}
                    onChange={(e) => toggleSelectOne(it.id, e)}
                    style={{
                      position: 'absolute',
                      top: 4,
                      left: 4,
                      width: 17,
                      height: 17,
                      cursor: 'pointer',
                      accentColor: '#ef4444',
                    }}
                  />

                  {/* Keypoint count tag */}
                  <div
                    style={{
                      position: 'absolute',
                      bottom: 0,
                      left: 0,
                      right: 0,
                      background: 'rgba(0,0,0,0.75)',
                      fontSize: 10,
                      fontWeight: 700,
                      color: it.kpts_count >= 10 ? '#4ade80' : it.kpts_count >= 6 ? '#facc15' : '#f87171',
                      padding: '2px 4px',
                      display: 'flex',
                      justifyContent: 'space-between',
                    }}
                  >
                    <span>{it.kpts_count} pts</span>
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        {/* Center: Interactive Canvas with Zoom & Pan */}
        <div
          style={{
            background: '#131c26',
            border: '1px solid #1e2d3d',
            borderRadius: 10,
            padding: 12,
            display: 'flex',
            flexDirection: 'column',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 700, color: '#e2e8f0' }}>
              📸 {currentItem?.filename || 'Aucune image'}
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <span style={{ fontSize: 12, color: zoomLevel > 1.0 ? '#38bdf8' : '#64748b', fontWeight: 600 }}>
                {zoomLevel > 1.0 ? `🔎 Zoom ${Math.round(zoomLevel * 100)}% (Shift+Glisser pour déplacer)` : 'Molette pour zoomer'}
              </span>
              <span style={{ fontSize: 12, color: dirty ? '#facc15' : '#4ade80', fontWeight: 600 }}>
                {dirty ? '● Non sauvegardé' : '✓ Synchronisé'}
              </span>
            </div>
          </div>

          <div
            ref={containerRef}
            onWheel={handleWheel}
            style={{
              position: 'relative',
              width: '100%',
              flex: 1,
              background: '#000',
              borderRadius: 8,
              overflow: 'hidden',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: isPanning ? 'grabbing' : zoomLevel > 1.0 ? 'grab' : 'default',
            }}
          >
            {currentItem?.image_url ? (
              <div
                style={{
                  position: 'relative',
                  transform: `translate(${panOffset.x}px, ${panOffset.y}px) scale(${zoomLevel})`,
                  transformOrigin: 'center center',
                  transition: isPanning ? 'none' : 'transform 0.08s ease-out',
                }}
              >
                <img
                  ref={imgRef}
                  src={currentItem.image_url}
                  alt={currentItem.filename}
                  onLoad={redrawCanvas}
                  draggable={false}
                  style={{ width: '100%', height: 'auto', maxHeight: 640, objectFit: 'contain', display: 'block', userSelect: 'none' }}
                />
                <canvas
                  ref={canvasRef}
                  onMouseDown={handleMouseDown}
                  onMouseMove={handleMouseMove}
                  onMouseUp={handleMouseUp}
                  onContextMenu={(e) => e.preventDefault()}
                  style={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    width: '100%',
                    height: '100%',
                    cursor: draggingKptId ? 'grabbing' : isPanning ? 'grabbing' : 'crosshair',
                  }}
                />
              </div>
            ) : (
              <div style={{ color: '#64748b', fontSize: 14 }}>Sélectionnez une image dans la galerie.</div>
            )}
          </div>

          <div style={{ marginTop: 8, fontSize: 12, color: '#94a3b8', display: 'flex', justifyContent: 'space-between' }}>
            <span>
              🖱️ <b>Molette</b>: Zoom (100% à 500%) | <b>Shift + Glisser</b>: Déplacer la vue | <b>Clic gauche</b>: Placer/Déplacer point | <b>Clic droit</b>: Supprimer point
            </span>
            <span style={{ color: '#cbd5e1' }}>{statusMsg}</span>
          </div>
        </div>

        {/* Right: Keypoint Palette (P1..P33) */}
        <div
          style={{
            background: '#131c26',
            border: '1px solid #1e2d3d',
            borderRadius: 10,
            padding: 12,
            maxHeight: 740,
            overflowY: 'auto',
          }}
        >
          <div style={{ fontSize: 13, fontWeight: 800, color: '#38bdf8', marginBottom: 10 }}>
            🎯 Palette des 33 Points FIFA
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {Array.from({ length: 33 }, (_, i) => String(i + 1)).map((kStr) => {
              const hasPoint = Boolean(keypoints[kStr])
              const isSelected = activeKptId === kStr
              const label = labelsDict[kStr] || `Point P${kStr}`
              return (
                <button
                  key={kStr}
                  onClick={() => setActiveKptId(kStr)}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '5px 8px',
                    borderRadius: 6,
                    border: isSelected ? '1.5px solid #38bdf8' : '1px solid #1e293b',
                    background: isSelected ? '#0284c7' : hasPoint ? '#1e293b' : '#0b1116',
                    color: isSelected ? '#fff' : hasPoint ? '#86efac' : '#64748b',
                    fontSize: 11,
                    fontWeight: 600,
                    cursor: 'pointer',
                    textAlign: 'left',
                  }}
                >
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {label}
                  </span>
                  <span
                    style={{
                      fontSize: 10,
                      fontWeight: 800,
                      padding: '1px 5px',
                      borderRadius: 4,
                      background: hasPoint ? 'rgba(34,197,94,0.2)' : 'rgba(100,116,139,0.2)',
                      color: hasPoint ? '#4ade80' : '#94a3b8',
                    }}
                  >
                    {hasPoint ? 'VU' : '—'}
                  </span>
                </button>
              )
            })}
          </div>
        </div>
      </div>
    </div>
  )
}

const inputStyle = {
  background: '#0b1116',
  color: '#e2e8f0',
  border: '1px solid #334155',
  borderRadius: 6,
  padding: '4px 8px',
  fontSize: 12,
  fontWeight: 600,
}

const btnPreset = (active) => ({
  background: active ? '#0284c7' : '#1e293b',
  color: active ? '#fff' : '#cbd5e1',
  border: '1px solid #334155',
  borderRadius: 6,
  padding: '4px 8px',
  fontSize: 11,
  fontWeight: 600,
  cursor: 'pointer',
})

const btnNav = {
  background: '#1e293b',
  color: '#e2e8f0',
  border: '1px solid #334155',
  borderRadius: 6,
  padding: '5px 10px',
  fontSize: 12,
  fontWeight: 600,
  cursor: 'pointer',
}

const btnAction = {
  border: 'none',
  borderRadius: 6,
  padding: '6px 14px',
  fontSize: 12,
  fontWeight: 700,
  cursor: 'pointer',
}

const btnMiniZoom = {
  background: '#1e293b',
  color: '#e2e8f0',
  border: '1px solid #475569',
  borderRadius: 4,
  padding: '2px 7px',
  fontSize: 12,
  fontWeight: 700,
  cursor: 'pointer',
}
