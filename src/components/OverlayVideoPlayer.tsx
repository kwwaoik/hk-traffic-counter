import { Film, Pause, Play } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { t } from '../i18n/translations'
import type {
  AppLang,
  CameraOffsetSample,
  DetectionLine,
  SurveySession,
  TrackOverlayBox,
  TrajectoryFrameSample,
} from '../types/survey'
import { HK_CLASS_MAP } from '../types/taxonomy'
import { formatDurationHms } from '../utils/analytics'

export interface ReplaySeekRequest {
  clipIndex: number
  clipTimeSec: number
  nonce: number
}

interface OverlayVideoPlayerProps {
  lang: AppLang
  session: SurveySession
  clipFiles: Map<string, File>
  isAnalyzing: boolean
  livePreviewCanvasRef: React.RefObject<HTMLCanvasElement | null>
  liveOverlayBoxes: TrackOverlayBox[]
  liveCameraOffset?: CameraOffsetSample
  trajectories: TrajectoryFrameSample[]
  seekRequest?: ReplaySeekRequest | null
}

function drawOverlay(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  lines: DetectionLine[],
  boxes: TrackOverlayBox[],
  clockLabel: string,
  lang: AppLang,
  cameraOffset?: CameraOffsetSample,
) {
  ctx.clearRect(0, 0, w, h)

  const offX = (cameraOffset?.dx ?? 0) * w
  const offY = (cameraOffset?.dy ?? 0) * h

  // Draw enabled virtual detection lines shifted by cameraOffset so lines stay locked to the road
  for (const line of lines) {
    if (!line.enabled) continue
    const x1 = line.p1.x * w + offX
    const y1 = line.p1.y * h + offY
    const x2 = line.p2.x * w + offX
    const y2 = line.p2.y * h + offY

    ctx.strokeStyle = line.color
    ctx.lineWidth = 3
    ctx.beginPath()
    ctx.moveTo(x1, y1)
    ctx.lineTo(x2, y2)
    ctx.stroke()

    const mx = (x1 + x2) * 0.5
    const my = (y1 + y2) * 0.5
    ctx.font = 'bold 11px sans-serif'
    const text = line.name
    const tw = ctx.measureText(text).width + 10
    ctx.fillStyle = 'rgba(15, 23, 42, 0.78)'
    ctx.fillRect(mx - tw / 2, my - 18, tw, 17)
    ctx.fillStyle = '#F8FAFC'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(text, mx, my - 9.5)
  }

  // Draw tracked bounding boxes + HK classes
  ctx.textAlign = 'left'
  ctx.textBaseline = 'alphabetic'
  for (const b of boxes) {
    const meta = HK_CLASS_MAP[b.classId]
    const x = b.bbox.x1 * w
    const y = b.bbox.y1 * h
    const bw = Math.max(2, (b.bbox.x2 - b.bbox.x1) * w)
    const bh = Math.max(2, (b.bbox.y2 - b.bbox.y1) * h)

    const color = b.needsReview ? '#F59E0B' : meta.color
    ctx.strokeStyle = color
    ctx.lineWidth = 2.5
    ctx.strokeRect(x, y, bw, bh)

    // Bottom-center crossing anchor dot
    const ax = (b.bbox.x1 + b.bbox.x2) * 0.5 * w
    const ay = b.bbox.y2 * h
    ctx.fillStyle = '#FACC15'
    ctx.beginPath()
    ctx.arc(ax, ay, 3.5, 0, Math.PI * 2)
    ctx.fill()

    const label = `#${b.trackId} ${lang === 'zh-HK' ? meta.shortZh : meta.code} ${Math.round(
      b.confidence * 100,
    )}%`
    ctx.font = 'bold 11px sans-serif'
    const lw = ctx.measureText(label).width + 10
    const ly = Math.max(18, y)
    ctx.fillStyle = color
    ctx.fillRect(x, ly - 18, lw, 18)
    ctx.fillStyle = '#FFFFFF'
    ctx.fillText(label, x + 5, ly - 5)
  }

  // Clock & Stabilization HUD
  const stabTag = cameraOffset
    ? ` • ${lang === 'zh-HK' ? '防震' : 'Stab'} ${offX >= 0 ? '+' : ''}${Math.round(offX)},${
        offY >= 0 ? '+' : ''
      }${Math.round(offY)}px`
    : ''
  const hudText = `${clockLabel}${stabTag}`.trim()
  if (hudText) {
    ctx.font = '600 12px monospace'
    const cw = ctx.measureText(hudText).width + 16
    ctx.fillStyle = 'rgba(15, 23, 42, 0.82)'
    ctx.fillRect(10, 10, cw, 22)
    ctx.fillStyle = '#F8FAFC'
    ctx.fillText(hudText, 18, 25)
  }
}

export function OverlayVideoPlayer({
  lang,
  session,
  clipFiles,
  isAnalyzing,
  livePreviewCanvasRef,
  liveOverlayBoxes,
  liveCameraOffset,
  trajectories,
  seekRequest,
}: OverlayVideoPlayerProps) {
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const replayVideoRef = useRef<HTMLVideoElement | null>(null)
  const [selectedClipIndex, setSelectedClipIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [currentTimeSec, setCurrentTimeSec] = useState(0)
  const [durationSec, setDurationSec] = useState(0)
  const lastSeekNonceRef = useRef<number | null>(null)

  const effectiveClipIndex =
    seekRequest && !isAnalyzing ? seekRequest.clipIndex : selectedClipIndex

  const currentClipMeta = session.clips[effectiveClipIndex]
  const currentFile = currentClipMeta ? clipFiles.get(currentClipMeta.id) : undefined

  const clipTrajectories = useMemo(
    () => trajectories.filter((tr) => tr.clipIndex === effectiveClipIndex),
    [trajectories, effectiveClipIndex],
  )

  const [clipUrl, setClipUrl] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    const url = currentFile ? URL.createObjectURL(currentFile) : null
    Promise.resolve().then(() => {
      if (!cancelled) setClipUrl(url)
    })
    return () => {
      cancelled = true
      if (url) URL.revokeObjectURL(url)
    }
  }, [currentFile])

  // Handle jump requests from QA table
  useEffect(() => {
    if (!seekRequest || isAnalyzing) return
    if (lastSeekNonceRef.current === seekRequest.nonce) return
    lastSeekNonceRef.current = seekRequest.nonce
    const timer = window.setTimeout(() => {
      setSelectedClipIndex(seekRequest.clipIndex)
      const v = replayVideoRef.current
      if (v) {
        const target = Math.max(0, seekRequest.clipTimeSec - 1.5)
        v.currentTime = target
        setCurrentTimeSec(target)
        v.play().then(() => setPlaying(true)).catch(() => {})
      }
    }, 150)
    return () => window.clearTimeout(timer)
  }, [seekRequest, isAnalyzing])

  // Live analysis overlay rendering
  useEffect(() => {
    if (!isAnalyzing || session.hideLivePreview) return
    const canvas = overlayCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    drawOverlay(
      ctx,
      canvas.width,
      canvas.height,
      session.lines,
      liveOverlayBoxes,
      'LIVE AI',
      lang,
      session.stabilizeCamera ?? true ? liveCameraOffset : undefined,
    )
  }, [
    isAnalyzing,
    session.hideLivePreview,
    session.stabilizeCamera,
    liveOverlayBoxes,
    liveCameraOffset,
    session.lines,
    lang,
  ])

  // Post-analysis smooth overlay sync via requestAnimationFrame
  useEffect(() => {
    if (isAnalyzing) return
    let rafId = 0

    const renderFrame = () => {
      const canvas = overlayCanvasRef.current
      const video = replayVideoRef.current
      if (canvas) {
        const ctx = canvas.getContext('2d')
        if (ctx) {
          const t = video ? video.currentTime : currentTimeSec
          // Binary/linear search nearest trajectory sample within 0.35s
          let best: TrajectoryFrameSample | null = null
          let bestDiff = 0.35
          for (const tr of clipTrajectories) {
            const diff = Math.abs(tr.clipTimeSec - t)
            if (diff < bestDiff) {
              bestDiff = diff
              best = tr
            }
          }
          const stitchedSec = (currentClipMeta?.offsetSec || 0) + t
          const clockStr = new Date(
            session.startTimeMs + Math.round(stitchedSec * 1000),
          ).toLocaleTimeString([], { hour12: false })
          drawOverlay(
            ctx,
            canvas.width,
            canvas.height,
            session.lines,
            best ? best.boxes : [],
            clockStr,
            lang,
            session.stabilizeCamera ?? true ? best?.cameraOffset : undefined,
          )
        }
      }
      if (playing) {
        rafId = requestAnimationFrame(renderFrame)
      }
    }

    renderFrame()
    return () => {
      if (rafId) cancelAnimationFrame(rafId)
    }
  }, [isAnalyzing, playing, currentTimeSec, clipTrajectories, currentClipMeta, session, lang])

  const togglePlay = () => {
    const v = replayVideoRef.current
    if (!v) return
    if (v.paused) {
      v.play().then(() => setPlaying(true)).catch(() => {})
    } else {
      v.pause()
      setPlaying(false)
    }
  }

  return (
    <section className="surface-card">
      <div className="card-header">
        <div>
          <h2 className="card-title">
            <Film size={16} />
            {t(lang, 'replayModeTitle')}
          </h2>
          <p className="card-subtitle">{t(lang, 'replayHint')}</p>
        </div>

        {!isAnalyzing && session.clips.length > 0 && (
          <select
            id="select-replay-clip"
            className="select"
            style={{ width: 'auto', maxWidth: 260 }}
            value={selectedClipIndex}
            onChange={(e) => {
              setSelectedClipIndex(Number(e.target.value))
              setPlaying(false)
            }}
          >
            {session.clips.map((c, idx) => (
              <option key={c.id} value={idx}>
                #{idx + 1} {c.name}
              </option>
            ))}
          </select>
        )}
      </div>

      <div className="video-stage">
        {isAnalyzing ? (
          session.hideLivePreview ? (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                display: 'grid',
                placeItems: 'center',
                color: '#CBD5E1',
                padding: 20,
                textAlign: 'center',
                fontSize: 13.5,
                zIndex: 3,
              }}
            >
              {lang === 'zh-HK'
                ? '已啟用極速背景分析（分析時隱藏即時預覽），請留意上方進度條與即時累計數字。分析完成後可於此處正常播放疊加框框回放。'
                : 'Ultra-fast background mode active (live preview hidden for maximum CPU speed). Track progress & live counters above.'}
            </div>
          ) : (
            <canvas
              ref={livePreviewCanvasRef}
              width={960}
              height={540}
              style={{ zIndex: 1 }}
            />
          )
        ) : clipUrl ? (
          <video
            ref={replayVideoRef}
            src={clipUrl}
            muted
            playsInline
            onLoadedMetadata={(e) => setDurationSec(e.currentTarget.duration || 0)}
            onTimeUpdate={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
            onEnded={() => setPlaying(false)}
          />
        ) : (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'grid',
              placeItems: 'center',
              color: '#CBD5E1',
              padding: 20,
              textAlign: 'center',
              fontSize: 13,
            }}
          >
            {session.isDemo
              ? lang === 'zh-HK'
                ? '目前為示範專案（無實體影片檔）。你可以切換至「3. 覆核與學習」或「4. 報告與匯出」體驗全部報表及即時學習功能，或新增專案上傳真實影片。'
                : 'Demo survey has no raw local video attached. Explore Review & Report tabs or create a New Survey with your own video.'
              : lang === 'zh-HK'
                ? '尚未掛載實體影片檔案，請在「1. 專案與畫線」重新選擇本機影片。'
                : 'No local video file attached. Re-attach clips in Setup.'}
          </div>
        )}

        <canvas
          ref={overlayCanvasRef}
          width={960}
          height={540}
          style={{ pointerEvents: 'none', zIndex: 2 }}
        />
      </div>

      {!isAnalyzing && clipUrl && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            marginTop: 10,
          }}
        >
          <button
            id="btn-replay-toggle"
            type="button"
            className="btn btn-sm btn-primary"
            onClick={togglePlay}
          >
            {playing ? <Pause size={14} /> : <Play size={14} />}
            {playing
              ? lang === 'zh-HK'
                ? '暫停'
                : 'Pause'
              : lang === 'zh-HK'
                ? '播放'
                : 'Play'}
          </button>

          <input
            id="slider-replay-time"
            type="range"
            min={0}
            max={Math.max(0.1, durationSec)}
            step={0.1}
            value={currentTimeSec}
            style={{ flex: 1 }}
            onChange={(e) => {
              const tVal = Number(e.target.value)
              setCurrentTimeSec(tVal)
              if (replayVideoRef.current) {
                replayVideoRef.current.currentTime = tVal
              }
            }}
          />

          <span className="mono" style={{ fontSize: 12, color: 'var(--ink-secondary)' }}>
            {formatDurationHms(currentTimeSec)} / {formatDurationHms(durationSec)}
          </span>
        </div>
      )}
    </section>
  )
}
