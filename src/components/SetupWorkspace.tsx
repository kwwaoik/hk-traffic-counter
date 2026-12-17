import { ArrowDown, ArrowUp, Cpu, FileVideo, PlayCircle, Settings2, Trash2, UploadCloud } from 'lucide-react'
import { useState } from 'react'
import { readVideoMeta } from '../ai/videoPipeline'
import { t } from '../i18n/translations'
import type {
  AppLang,
  CameraPreset,
  DetectionLine,
  SurveySession,
  VideoClipMeta,
  YoloModelVariant,
} from '../types/survey'
import { formatDurationHms, formatTimeHm } from '../utils/analytics'
import { LineCanvasEditor } from './LineCanvasEditor'

interface SetupWorkspaceProps {
  lang: AppLang
  session: SurveySession
  clipFiles: Map<string, File>
  presets: CameraPreset[]
  onUpdateSession: (updated: SurveySession) => void
  onAttachClipFiles: (added: Array<{ meta: VideoClipMeta; file: File }>, replaceClipId?: string) => void
  onRemoveClip: (clipId: string) => void
  onMoveClip: (clipId: string, dir: -1 | 1) => void
  onSavePreset: (name: string) => void
  onLoadPreset: (presetId: string) => void
  onDeletePreset: (presetId: string) => void
  onProceedToAnalyze: () => void
}

function toDatetimeLocalValue(ms: number): string {
  const d = new Date(ms)
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(
    d.getMinutes(),
  )}`
}

export function SetupWorkspace({
  lang,
  session,
  clipFiles,
  presets,
  onUpdateSession,
  onAttachClipFiles,
  onRemoveClip,
  onMoveClip,
  onSavePreset,
  onLoadPreset,
  onDeletePreset,
  onProceedToAnalyze,
}: SetupWorkspaceProps) {
  const [dragOver, setDragOver] = useState(false)
  const [readingFiles, setReadingFiles] = useState(false)
  const [fileError, setFileError] = useState('')

  const handleFilesSelected = async (files: FileList | null, replaceClipId?: string) => {
    if (!files || files.length === 0) return
    setFileError('')
    setReadingFiles(true)
    try {
      const sorted = Array.from(files).sort((a, b) => a.name.localeCompare(b.name))
      const results: Array<{ meta: VideoClipMeta; file: File }> = []
      for (const file of sorted) {
        const info = await readVideoMeta(file)
        results.push({
          file,
          meta: {
            id: replaceClipId || `clip_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
            name: file.name,
            sizeBytes: file.size,
            durationSec: info.durationSec,
            width: info.width,
            height: info.height,
            offsetSec: 0,
            lastModified: file.lastModified,
          },
        })
        if (replaceClipId) break
      }
      onAttachClipFiles(results, replaceClipId)
    } catch (err) {
      setFileError(err instanceof Error ? err.message : String(err))
    } finally {
      setReadingFiles(false)
    }
  }

  const handleLoadSampleClip = async () => {
    setFileError('')
    setReadingFiles(true)
    try {
      const res = await fetch('./sample_traffic.mp4')
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const blob = await res.blob()
      const file = new File([blob], 'sample_traffic.mp4', { type: 'video/mp4' })
      const info = await readVideoMeta(file)
      onAttachClipFiles([
        {
          file,
          meta: {
            id: `clip_sample_${Date.now()}`,
            name: file.name,
            sizeBytes: file.size,
            durationSec: info.durationSec,
            width: info.width,
            height: info.height,
            offsetSec: 0,
            lastModified: Date.now(),
          },
        },
      ])
    } catch (err) {
      setFileError(err instanceof Error ? err.message : String(err))
    } finally {
      setReadingFiles(false)
    }
  }

  const totalDurationSec = session.clips.reduce((s, c) => s + c.durationSec, 0)
  const firstAttachedFile = session.clips.map((c) => clipFiles.get(c.id)).find(Boolean) || null

  return (
    <div className="grid-2col">
      <div className="grid-setup-left">
        {/* Survey Metadata */}
        <section className="surface-card">
          <div className="card-header">
            <h2 className="card-title">
              <Settings2 size={16} />
              {t(lang, 'surveyInfoTitle')}
            </h2>
          </div>

          <div className="field-grid">
            <div className="field field-full">
              <label htmlFor="input-survey-name" className="field-label">
                {t(lang, 'surveyNameLabel')}
              </label>
              <input
                id="input-survey-name"
                className="input"
                value={session.name}
                onChange={(e) => onUpdateSession({ ...session, name: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="input-survey-location" className="field-label">
                {t(lang, 'locationLabel')}
              </label>
              <input
                id="input-survey-location"
                className="input"
                value={session.location}
                placeholder={lang === 'zh-HK' ? '如：彌敦道近旺角道' : 'e.g. Nathan Rd / Mong Kok Rd'}
                onChange={(e) => onUpdateSession({ ...session, location: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor="input-surveyor" className="field-label">
                {t(lang, 'surveyorLabel')}
              </label>
              <input
                id="input-surveyor"
                className="input"
                value={session.surveyor}
                onChange={(e) => onUpdateSession({ ...session, surveyor: e.target.value })}
              />
            </div>

            <div className="field field-full">
              <label htmlFor="input-start-time" className="field-label">
                {t(lang, 'startTimeLabel')}
              </label>
              <input
                id="input-start-time"
                type="datetime-local"
                className="input mono"
                value={toDatetimeLocalValue(session.startTimeMs)}
                onChange={(e) => {
                  const parsed = new Date(e.target.value).getTime()
                  if (!Number.isNaN(parsed)) {
                    onUpdateSession({ ...session, startTimeMs: parsed })
                  }
                }}
              />
            </div>
          </div>
        </section>

        {/* Multi-clip Timeline */}
        <section className="surface-card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <FileVideo size={16} />
                {t(lang, 'clipsTitle')}
              </h2>
              <p className="card-subtitle">
                {t(lang, 'totalDuration')}: <strong className="mono">{formatDurationHms(totalDurationSec)}</strong>
              </p>
            </div>
          </div>

          <div
            className={`dropzone ${dragOver ? 'is-dragover' : ''}`}
            onDragOver={(e) => {
              e.preventDefault()
              setDragOver(true)
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragOver(false)
              handleFilesSelected(e.dataTransfer.files)
            }}
          >
            <UploadCloud size={22} color="var(--navy-primary)" />
            <p style={{ fontSize: 12.5, color: 'var(--ink-secondary)', maxWidth: 420 }}>
              {t(lang, 'clipsDropHint')}
            </p>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', justifyContent: 'center' }}>
              <label htmlFor="input-video-clips" className="btn btn-primary btn-sm" style={{ cursor: 'pointer' }}>
                {readingFiles
                  ? lang === 'zh-HK'
                    ? '讀取影片資料中...'
                    : 'Reading metadata...'
                  : t(lang, 'clipsAddBtn')}
              </label>
              <button
                id="btn-load-sample-video"
                type="button"
                className="btn btn-sm"
                disabled={readingFiles}
                onClick={handleLoadSampleClip}
              >
                <PlayCircle size={14} />
                {t(lang, 'loadSampleVideo')}
              </button>
            </div>
            <input
              id="input-video-clips"
              type="file"
              multiple
              accept="video/*,.mp4,.mov,.webm,.m4v"
              style={{ display: 'none' }}
              onChange={(e) => handleFilesSelected(e.target.files)}
            />
          </div>

          {fileError && (
            <div className="notice-banner notice-red" style={{ marginTop: 10 }}>
              <span>{fileError}</span>
            </div>
          )}

          {session.clips.length > 0 && (
            <div className="clip-list">
              {session.clips.map((clip, idx) => {
                const hasFile = clipFiles.has(clip.id)
                const startClock = session.startTimeMs + Math.round(clip.offsetSec * 1000)
                const endClock = startClock + Math.round(clip.durationSec * 1000)
                return (
                  <div key={clip.id} className="clip-item">
                    <div className="clip-meta">
                      <span className="clip-name">
                        #{idx + 1} {clip.name}
                      </span>
                      <span className="clip-sub mono">
                        {formatTimeHm(startClock)}→{formatTimeHm(endClock)} ({formatDurationHms(clip.durationSec)}) •{' '}
                        {clip.width}×{clip.height} • {(clip.sizeBytes / 1e6).toFixed(1)} MB
                      </span>
                      {!hasFile && (
                        <span style={{ fontSize: 11.5, color: 'var(--amber-ink)' }}>
                          {t(lang, 'clipsMissingReattach')}
                        </span>
                      )}
                    </div>

                    <div style={{ display: 'flex', gap: 5, flexShrink: 0, alignItems: 'center' }}>
                      {!hasFile && !session.isDemo && (
                        <>
                          <label
                            htmlFor={`reattach-${clip.id}`}
                            className="btn btn-sm btn-amber"
                            style={{ cursor: 'pointer' }}
                          >
                            {t(lang, 'clipsReattachBtn')}
                          </label>
                          <input
                            id={`reattach-${clip.id}`}
                            type="file"
                            accept="video/*,.mp4,.mov,.webm,.m4v"
                            style={{ display: 'none' }}
                            onChange={(e) => handleFilesSelected(e.target.files, clip.id)}
                          />
                        </>
                      )}
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={idx === 0}
                        title={t(lang, 'clipsMoveUp')}
                        onClick={() => onMoveClip(clip.id, -1)}
                      >
                        <ArrowUp size={13} />
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={idx === session.clips.length - 1}
                        title={t(lang, 'clipsMoveDown')}
                        onClick={() => onMoveClip(clip.id, 1)}
                      >
                        <ArrowDown size={13} />
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        title={t(lang, 'clipsRemove')}
                        onClick={() => onRemoveClip(clip.id)}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </section>

        {/* AI Settings */}
        <section className="surface-card">
          <div className="card-header">
            <h2 className="card-title">
              <Cpu size={16} />
              {t(lang, 'aiEngineTitle')}
            </h2>
          </div>

          <div className="field-grid">
            <div className="field field-full">
              <label htmlFor="select-yolo-variant" className="field-label">
                {t(lang, 'yoloVariantLabel')}
              </label>
              <select
                id="select-yolo-variant"
                className="select"
                value={session.yoloVariant}
                onChange={(e) =>
                  onUpdateSession({ ...session, yoloVariant: e.target.value as YoloModelVariant })
                }
              >
                <option value="yolov10n">{t(lang, 'yoloFast')}</option>
                <option value="yolov10s">{t(lang, 'yoloAccurate')}</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="select-sample-fps" className="field-label">
                {t(lang, 'sampleFpsLabel')}
              </label>
              <select
                id="select-sample-fps"
                className="select"
                value={session.sampleFps}
                onChange={(e) =>
                  onUpdateSession({
                    ...session,
                    sampleFps: Number(e.target.value) as 3 | 5 | 8 | 12 | 15,
                  })
                }
              >
                <option value={3}>3 FPS ({lang === 'zh-HK' ? '2 小時超長片極速省時' : 'Ultra-Fast / 2hr+'})</option>
                <option value={5}>5 FPS ({lang === 'zh-HK' ? '文書機推薦平衡' : 'Office PC Recommended'})</option>
                <option value={8}>8 FPS ({lang === 'zh-HK' ? '標準流暢' : 'Standard Smooth'})</option>
                <option value={12}>12 FPS ({lang === 'zh-HK' ? '高流暢度' : 'High FPS'})</option>
                <option value={15}>15 FPS ({lang === 'zh-HK' ? '極細車流' : 'Max Detail'})</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="input-conf-threshold" className="field-label">
                {t(lang, 'confThresholdLabel')}: <span className="mono">{Math.round(session.confidenceThreshold * 100)}%</span>
              </label>
              <input
                id="input-conf-threshold"
                type="range"
                min={0.4}
                max={0.9}
                step={0.02}
                value={session.confidenceThreshold}
                onChange={(e) =>
                  onUpdateSession({ ...session, confidenceThreshold: Number(e.target.value) })
                }
              />
            </div>

            <div className="field field-full" style={{ gap: 8, marginTop: 4 }}>
              <label
                htmlFor="chk-stabilize-camera"
                style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 12.5, cursor: 'pointer' }}
              >
                <input
                  id="chk-stabilize-camera"
                  type="checkbox"
                  checked={session.stabilizeCamera ?? true}
                  onChange={(e) =>
                    onUpdateSession({ ...session, stabilizeCamera: e.target.checked })
                  }
                />
                {t(lang, 'stabilizeCameraLabel')}
              </label>

              <label
                htmlFor="chk-hide-preview"
                style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 12.5, cursor: 'pointer' }}
              >
                <input
                  id="chk-hide-preview"
                  type="checkbox"
                  checked={session.hideLivePreview ?? false}
                  onChange={(e) =>
                    onUpdateSession({ ...session, hideLivePreview: e.target.checked })
                  }
                />
                {t(lang, 'hideLivePreviewLabel')}
              </label>

              <label
                htmlFor="chk-coarse-only"
                style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 12.5, cursor: 'pointer' }}
              >
                <input
                  id="chk-coarse-only"
                  type="checkbox"
                  checked={session.coarseOnlyFastMode ?? false}
                  onChange={(e) =>
                    onUpdateSession({ ...session, coarseOnlyFastMode: e.target.checked })
                  }
                />
                {t(lang, 'coarseOnlyFastModeLabel')}
              </label>
            </div>
          </div>

          <p className="card-subtitle" style={{ marginTop: 8 }}>
            {t(lang, 'sampleFpsHint')}
          </p>
        </section>
      </div>

      <div className="grid-setup-right">
        <LineCanvasEditor
          lang={lang}
          previewFile={firstAttachedFile}
          lines={session.lines}
          wholeFrameFallback={session.wholeFrameFallback}
          presets={presets}
          onChangeLines={(lines: DetectionLine[]) => onUpdateSession({ ...session, lines })}
          onToggleWholeFrame={(wholeFrameFallback: boolean) =>
            onUpdateSession({ ...session, wholeFrameFallback })
          }
          onSavePreset={onSavePreset}
          onLoadPreset={onLoadPreset}
          onDeletePreset={onDeletePreset}
        />

        <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
          <button
            id="btn-proceed-analyze"
            type="button"
            className="btn btn-primary"
            style={{ padding: '10px 20px', fontSize: 14 }}
            onClick={onProceedToAnalyze}
          >
            <PlayCircle size={17} />
            {t(lang, 'goToAnalyze')}
          </button>
        </div>
      </div>
    </div>
  )
}
