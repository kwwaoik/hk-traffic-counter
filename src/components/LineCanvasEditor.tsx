import { BookmarkPlus, FolderOpen, PenTool, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { t } from '../i18n/translations'
import type {
  AppLang,
  CameraPreset,
  DetectionLine,
  LineFilter,
  NormalizedPoint,
} from '../types/survey'

const LINE_COLORS = ['#1D4ED8', '#D97706', '#0F766E', '#C83E37', '#4338CA', '#0369A1']

interface LineCanvasEditorProps {
  lang: AppLang
  previewFile?: File | null
  lines: DetectionLine[]
  wholeFrameFallback: boolean
  presets: CameraPreset[]
  onChangeLines: (lines: DetectionLine[]) => void
  onToggleWholeFrame: (val: boolean) => void
  onSavePreset: (name: string) => void
  onLoadPreset: (presetId: string) => void
  onDeletePreset: (presetId: string) => void
}

export function LineCanvasEditor({
  lang,
  previewFile,
  lines,
  wholeFrameFallback,
  presets,
  onChangeLines,
  onToggleWholeFrame,
  onSavePreset,
  onLoadPreset,
  onDeletePreset,
}: LineCanvasEditorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const [videoReadyUrl, setVideoReadyUrl] = useState<string | null>(null)
  const [drawingMode, setDrawingMode] = useState(false)
  const [pendingPointA, setPendingPointA] = useState<NormalizedPoint | null>(null)
  const [hoverPoint, setHoverPoint] = useState<NormalizedPoint | null>(null)
  const [draggingHandle, setDraggingHandle] = useState<{
    lineId: string
    endpoint: 'p1' | 'p2'
  } | null>(null)
  const [presetName, setPresetName] = useState('')
  const [selectedPresetId, setSelectedPresetId] = useState('')

  useEffect(() => {
    let cancelled = false
    const url = previewFile ? URL.createObjectURL(previewFile) : null
    Promise.resolve().then(() => {
      if (!cancelled) setVideoReadyUrl(url)
    })
    return () => {
      cancelled = true
      if (url) URL.revokeObjectURL(url)
    }
  }, [previewFile])

  // Draw synthetic calibration scene if no video file, plus all lines & direction arrows
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const w = canvas.width
    const h = canvas.height
    ctx.clearRect(0, 0, w, h)

    if (!videoReadyUrl) {
      // Crisp HK street perspective calibration grid (only when no video attached yet)
      ctx.fillStyle = '#1E293B'
      ctx.fillRect(0, 0, w, h)

      // Sidewalks
      ctx.fillStyle = '#334155'
      ctx.beginPath()
      ctx.moveTo(0, h * 0.25)
      ctx.lineTo(w * 0.16, h * 0.25)
      ctx.lineTo(w * 0.08, h)
      ctx.lineTo(0, h)
      ctx.closePath()
      ctx.fill()

      ctx.beginPath()
      ctx.moveTo(w * 0.84, h * 0.25)
      ctx.lineTo(w, h * 0.25)
      ctx.lineTo(w, h)
      ctx.lineTo(w * 0.92, h)
      ctx.closePath()
      ctx.fill()

      // Center median & lane dashes
      ctx.strokeStyle = '#94A3B8'
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.moveTo(w * 0.5, h * 0.22)
      ctx.lineTo(w * 0.5, h)
      ctx.stroke()

      ctx.setLineDash([14, 14])
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.5)'
      ctx.beginPath()
      ctx.moveTo(w * 0.33, h * 0.25)
      ctx.lineTo(w * 0.28, h)
      ctx.moveTo(w * 0.67, h * 0.25)
      ctx.lineTo(w * 0.72, h)
      ctx.stroke()
      ctx.setLineDash([])

      ctx.fillStyle = 'rgba(248, 250, 252, 0.75)'
      ctx.font = '600 13px sans-serif'
      ctx.textAlign = 'center'
      ctx.fillText(
        lang === 'zh-HK'
          ? '尚未載入實體影片檔案 — 可先在此校準畫面預覽及編輯偵測線'
          : 'No local video file attached yet — preview & calibrate detection lines here',
        w * 0.5,
        h * 0.14,
      )
      ctx.textAlign = 'left'
    }

    const drawLine = (
      p1: NormalizedPoint,
      p2: NormalizedPoint,
      color: string,
      label: string,
      dirAB: string,
      enabled: boolean,
      isPreview = false,
    ) => {
      const x1 = p1.x * w
      const y1 = p1.y * h
      const x2 = p2.x * w
      const y2 = p2.y * h

      ctx.save()
      ctx.globalAlpha = enabled ? 1 : 0.38
      ctx.strokeStyle = color
      ctx.lineWidth = isPreview ? 2.5 : 3.5
      if (isPreview) ctx.setLineDash([6, 6])

      ctx.beginPath()
      ctx.moveTo(x1, y1)
      ctx.lineTo(x2, y2)
      ctx.stroke()
      ctx.setLineDash([])

      // Endpoint handles
      for (const [hx, hy, tag] of [
        [x1, y1, 'A'],
        [x2, y2, 'B'],
      ] as const) {
        ctx.fillStyle = '#FFFFFF'
        ctx.strokeStyle = color
        ctx.lineWidth = 2.5
        ctx.beginPath()
        ctx.arc(hx, hy, 7, 0, Math.PI * 2)
        ctx.fill()
        ctx.stroke()
        ctx.fillStyle = '#0F172A'
        ctx.font = 'bold 9px sans-serif'
        ctx.textAlign = 'center'
        ctx.textBaseline = 'middle'
        ctx.fillText(tag, hx, hy)
      }

      // Normal direction arrow (A->B cross-product side)
      const mx = (x1 + x2) * 0.5
      const my = (y1 + y2) * 0.5
      const dx = x2 - x1
      const dy = y2 - y1
      const len = Math.hypot(dx, dy) || 1
      const nx = -dy / len
      const ny = dx / len
      const ax = mx + nx * 24
      const ay = my + ny * 24

      ctx.strokeStyle = '#FACC15'
      ctx.fillStyle = '#FACC15'
      ctx.lineWidth = 2.5
      ctx.beginPath()
      ctx.moveTo(mx, my)
      ctx.lineTo(ax, ay)
      ctx.stroke()

      const ang = Math.atan2(ny, nx)
      ctx.beginPath()
      ctx.moveTo(ax, ay)
      ctx.lineTo(ax - 8 * Math.cos(ang - 0.5), ay - 8 * Math.sin(ang - 0.5))
      ctx.lineTo(ax - 8 * Math.cos(ang + 0.5), ay - 8 * Math.sin(ang + 0.5))
      ctx.closePath()
      ctx.fill()

      // Line badge label
      if (label) {
        const text = `${label} • ${dirAB}`
        ctx.font = 'bold 12px sans-serif'
        const tw = ctx.measureText(text).width + 14
        ctx.fillStyle = 'rgba(15, 23, 42, 0.82)'
        ctx.fillRect(mx - tw / 2, my - 26, tw, 20)
        ctx.fillStyle = '#F8FAFC'
        ctx.textAlign = 'center'
        ctx.textBaseline = 'middle'
        ctx.fillText(text, mx, my - 16)
      }
      ctx.restore()
    }

    for (const line of lines) {
      drawLine(line.p1, line.p2, line.color, line.name, line.dirABLabel, line.enabled)
    }

    if (drawingMode && pendingPointA) {
      const target = hoverPoint || pendingPointA
      drawLine(pendingPointA, target, '#F59E0B', 'New Line', 'A→B', true, true)
    }
  }, [lines, videoReadyUrl, drawingMode, pendingPointA, hoverPoint, lang])

  const toNormalized = (e: React.MouseEvent<HTMLCanvasElement>): NormalizedPoint => {
    const rect = e.currentTarget.getBoundingClientRect()
    const x = Math.max(0.01, Math.min(0.99, (e.clientX - rect.left) / rect.width))
    const y = Math.max(0.01, Math.min(0.99, (e.clientY - rect.top) / rect.height))
    return { x: Number(x.toFixed(4)), y: Number(y.toFixed(4)) }
  }

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = toNormalized(e)
    if (drawingMode) {
      if (!pendingPointA) {
        setPendingPointA(pt)
      } else {
        const idx = lines.length + 1
        const color = LINE_COLORS[(idx - 1) % LINE_COLORS.length]
        const newLine: DetectionLine = {
          id: `line_${Date.now()}_${idx}`,
          name: lang === 'zh-HK' ? `偵測線 ${idx}` : `Line ${idx}`,
          p1: pendingPointA,
          p2: pt,
          dirABLabel: lang === 'zh-HK' ? '正向 A→B' : 'Dir A→B',
          dirBALabel: lang === 'zh-HK' ? '反向 B→A' : 'Dir B→A',
          filter: 'all',
          color,
          enabled: true,
        }
        onChangeLines([...lines, newLine])
        setPendingPointA(null)
        setHoverPoint(null)
        setDrawingMode(false)
      }
      return
    }

    // Check if near any endpoint handle
    for (const line of lines) {
      if (Math.hypot(pt.x - line.p1.x, pt.y - line.p1.y) < 0.03) {
        setDraggingHandle({ lineId: line.id, endpoint: 'p1' })
        return
      }
      if (Math.hypot(pt.x - line.p2.x, pt.y - line.p2.y) < 0.03) {
        setDraggingHandle({ lineId: line.id, endpoint: 'p2' })
        return
      }
    }
  }

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = toNormalized(e)
    if (drawingMode && pendingPointA) {
      setHoverPoint(pt)
      return
    }
    if (draggingHandle) {
      onChangeLines(
        lines.map((l) =>
          l.id === draggingHandle.lineId ? { ...l, [draggingHandle.endpoint]: pt } : l,
        ),
      )
    }
  }

  const handleMouseUp = () => {
    if (draggingHandle) setDraggingHandle(null)
  }

  const updateLineField = <K extends keyof DetectionLine>(
    lineId: string,
    field: K,
    value: DetectionLine[K],
  ) => {
    onChangeLines(lines.map((l) => (l.id === lineId ? { ...l, [field]: value } : l)))
  }

  return (
    <section className="surface-card">
      <div className="card-header">
        <div>
          <h2 className="card-title">
            <PenTool size={16} />
            {t(lang, 'lineEditorTitle')}
          </h2>
          <p className="card-subtitle">
            {drawingMode
              ? t(lang, 'lineDrawingHint')
              : lang === 'zh-HK'
                ? '可拖動圓點 A/B 調整角度，黃色箭嘴代表「正向 A→B」方向'
                : 'Drag A/B handles to adjust; yellow arrow indicates A→B crossing direction'}
          </p>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            id="btn-draw-line"
            type="button"
            className={`btn btn-sm ${drawingMode ? 'btn-amber' : 'btn-primary'}`}
            onClick={() => {
              setDrawingMode((v) => !v)
              setPendingPointA(null)
            }}
          >
            <PenTool size={14} />
            {drawingMode
              ? lang === 'zh-HK'
                ? '取消畫線'
                : 'Cancel'
              : t(lang, 'lineDrawBtn')}
          </button>
        </div>
      </div>

      <div className="video-stage">
        {videoReadyUrl && (
          <video
            ref={videoRef}
            src={videoReadyUrl}
            muted
            playsInline
            preload="metadata"
            onLoadedData={() => {
              if (videoRef.current && videoRef.current.duration > 1) {
                videoRef.current.currentTime = 0.05
              }
            }}
          />
        )}
        <canvas
          ref={canvasRef}
          id="line-editor-canvas"
          className="interactive-canvas"
          width={960}
          height={540}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
        />
      </div>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          marginTop: 12,
          flexWrap: 'wrap',
        }}
      >
        <label
          htmlFor="chk-whole-frame-fallback"
          style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 12.5, cursor: 'pointer' }}
        >
          <input
            id="chk-whole-frame-fallback"
            type="checkbox"
            checked={wholeFrameFallback}
            onChange={(e) => onToggleWholeFrame(e.target.checked)}
          />
          {t(lang, 'lineWholeFrameToggle')}
        </label>

        <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
          <input
            id="input-preset-name"
            className="input"
            style={{ width: 150, padding: '5px 8px', fontSize: 12 }}
            placeholder={lang === 'zh-HK' ? '範本名稱 (如：旺角天橋)' : 'Preset name'}
            value={presetName}
            onChange={(e) => setPresetName(e.target.value)}
          />
          <button
            id="btn-save-preset"
            type="button"
            className="btn btn-sm"
            disabled={lines.length === 0 || !presetName.trim()}
            onClick={() => {
              onSavePreset(presetName.trim())
              setPresetName('')
            }}
          >
            <BookmarkPlus size={13} />
            {t(lang, 'linePresetSave')}
          </button>

          {presets.length > 0 && (
            <>
              <select
                id="select-camera-preset"
                className="select"
                style={{ width: 155, padding: '5px 8px', fontSize: 12 }}
                value={selectedPresetId}
                onChange={(e) => setSelectedPresetId(e.target.value)}
              >
                <option value="">{lang === 'zh-HK' ? '選擇已存範本...' : 'Select preset...'}</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} ({p.lines.length})
                  </option>
                ))}
              </select>
              <button
                id="btn-load-preset"
                type="button"
                className="btn btn-sm"
                disabled={!selectedPresetId}
                onClick={() => onLoadPreset(selectedPresetId)}
              >
                <FolderOpen size={13} />
                {t(lang, 'linePresetLoad')}
              </button>
              {selectedPresetId && (
                <button
                  id="btn-delete-preset"
                  type="button"
                  className="btn btn-sm btn-danger"
                  onClick={() => {
                    onDeletePreset(selectedPresetId)
                    setSelectedPresetId('')
                  }}
                >
                  <Trash2 size={13} />
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {lines.length > 0 && (
        <div className="clip-list">
          {lines.map((line) => (
            <div key={line.id} className="line-row">
              <input
                type="checkbox"
                checked={line.enabled}
                aria-label={`Enable ${line.name}`}
                onChange={(e) => updateLineField(line.id, 'enabled', e.target.checked)}
              />
              <input
                className="input"
                style={{ borderLeft: `4px solid ${line.color}`, padding: '5px 8px', fontSize: 12 }}
                value={line.name}
                aria-label={t(lang, 'lineName')}
                onChange={(e) => updateLineField(line.id, 'name', e.target.value)}
              />
              <input
                className="input"
                style={{ padding: '5px 8px', fontSize: 12 }}
                value={line.dirABLabel}
                aria-label={t(lang, 'lineDirAB')}
                onChange={(e) => updateLineField(line.id, 'dirABLabel', e.target.value)}
              />
              <input
                className="input"
                style={{ padding: '5px 8px', fontSize: 12 }}
                value={line.dirBALabel}
                aria-label={t(lang, 'lineDirBA')}
                onChange={(e) => updateLineField(line.id, 'dirBALabel', e.target.value)}
              />
              <select
                className="select"
                style={{ padding: '5px 8px', fontSize: 12 }}
                value={line.filter}
                aria-label={t(lang, 'lineFilter')}
                onChange={(e) => updateLineField(line.id, 'filter', e.target.value as LineFilter)}
              >
                <option value="all">{t(lang, 'filterAll')}</option>
                <option value="vehicles">{t(lang, 'filterVehicles')}</option>
                <option value="pedestrians">{t(lang, 'filterPedestrians')}</option>
              </select>
              <button
                type="button"
                className="btn btn-sm btn-danger"
                aria-label={`Delete ${line.name}`}
                onClick={() => onChangeLines(lines.filter((x) => x.id !== line.id))}
              >
                <Trash2 size={13} />
              </button>
            </div>
          ))}
        </div>
      )}
    </section>
  )
}
