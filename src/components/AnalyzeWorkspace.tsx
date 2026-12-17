import { AlertTriangle, Pause, Play, RotateCcw, Square } from 'lucide-react'
import type { ModelLoadProgress, PipelineProgress } from '../ai/videoPipeline'
import { t } from '../i18n/translations'
import type {
  AppLang,
  CountEvent,
  SurveySession,
  TrajectoryFrameSample,
} from '../types/survey'
import { HK_CLASSES, type HkClassId } from '../types/taxonomy'
import { formatDurationHms } from '../utils/analytics'
import { OverlayVideoPlayer, type ReplaySeekRequest } from './OverlayVideoPlayer'

interface AnalyzeWorkspaceProps {
  lang: AppLang
  session: SurveySession
  clipFiles: Map<string, File>
  events: CountEvent[]
  trajectories: TrajectoryFrameSample[]
  isRunning: boolean
  isPaused: boolean
  modelProgress: ModelLoadProgress | null
  pipelineProgress: PipelineProgress | null
  errorMessage: string
  livePreviewCanvasRef: React.RefObject<HTMLCanvasElement | null>
  seekRequest?: ReplaySeekRequest | null
  onStart: (resumeFromCheckpoint: boolean) => void
  onPause: () => void
  onResume: () => void
  onStop: () => void
  onOpenModels: () => void
}

export function AnalyzeWorkspace({
  lang,
  session,
  clipFiles,
  events,
  trajectories,
  isRunning,
  isPaused,
  modelProgress,
  pipelineProgress,
  errorMessage,
  livePreviewCanvasRef,
  seekRequest,
  onStart,
  onPause,
  onResume,
  onStop,
  onOpenModels,
}: AnalyzeWorkspaceProps) {
  const activeEvents = events.filter((e) => !e.deleted)
  const countsByClass = {} as Record<HkClassId, number>
  for (const c of HK_CLASSES) countsByClass[c.id] = 0
  for (const e of activeEvents) {
    countsByClass[e.classId] = (countsByClass[e.classId] || 0) + 1
  }

  const allFilesAttached =
    session.clips.length > 0 && session.clips.every((c) => clipFiles.has(c.id))
  const hasCheckpoint = Boolean(session.checkpoint && !isRunning && session.status !== 'completed')

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {hasCheckpoint && session.checkpoint && (
        <div className="notice-banner notice-amber">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <AlertTriangle size={16} />
            <span>
              {t(lang, 'resumeCheckpointTitle')} —{' '}
              <strong className="mono">
                Clip #{session.checkpoint.clipIndex + 1} @{' '}
                {formatDurationHms(session.checkpoint.videoTimeSec)}
              </strong>
            </span>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              id="btn-resume-checkpoint"
              type="button"
              className="btn btn-sm btn-amber"
              disabled={!allFilesAttached}
              onClick={() => onStart(true)}
            >
              <Play size={13} />
              {t(lang, 'resumeCheckpointBtn')}
            </button>
            <button
              id="btn-restart-from-zero"
              type="button"
              className="btn btn-sm"
              disabled={!allFilesAttached}
              onClick={() => onStart(false)}
            >
              <RotateCcw size={13} />
              {t(lang, 'discardCheckpointBtn')}
            </button>
          </div>
        </div>
      )}

      {errorMessage && (
        <div className="notice-banner notice-red">
          <span>{errorMessage}</span>
          <button type="button" className="btn btn-sm" onClick={onOpenModels}>
            {t(lang, 'modelSettings')}
          </button>
        </div>
      )}

      <section className="surface-card">
        <div className="card-header">
          <div>
            <h2 className="card-title">{t(lang, 'analysisProgress')}</h2>
            <p className="card-subtitle">
              {session.clips.length} {lang === 'zh-HK' ? '段影片' : 'clip(s)'} •{' '}
              {session.yoloVariant.toUpperCase()} @ {session.sampleFps} FPS
            </p>
          </div>

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {!isRunning ? (
              <button
                id="btn-start-analysis"
                type="button"
                className="btn btn-primary"
                disabled={!allFilesAttached}
                onClick={() => onStart(false)}
              >
                <Play size={15} />
                {t(lang, 'startAnalysis')}
              </button>
            ) : (
              <>
                {isPaused ? (
                  <button
                    id="btn-resume-analysis"
                    type="button"
                    className="btn btn-emerald"
                    onClick={onResume}
                  >
                    <Play size={15} />
                    {t(lang, 'resumeAnalysis')}
                  </button>
                ) : (
                  <button
                    id="btn-pause-analysis"
                    type="button"
                    className="btn btn-amber"
                    onClick={onPause}
                  >
                    <Pause size={15} />
                    {t(lang, 'pauseAnalysis')}
                  </button>
                )}
                <button
                  id="btn-stop-analysis"
                  type="button"
                  className="btn btn-danger"
                  onClick={onStop}
                >
                  <Square size={14} />
                  {t(lang, 'stopAnalysis')}
                </button>
              </>
            )}
          </div>
        </div>

        {modelProgress && (
          <div style={{ marginBottom: 12 }}>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                fontSize: 12,
                color: 'var(--ink-secondary)',
                marginBottom: 4,
              }}
            >
              <span className="mono">
                {modelProgress.stage === 'downloading'
                  ? `${lang === 'zh-HK' ? '載入模型' : 'Loading'} ${modelProgress.model}`
                  : `${lang === 'zh-HK' ? '初始化推論引擎' : 'Initializing'} ${modelProgress.model}`}
              </span>
              <span className="mono">
                {modelProgress.total > 1
                  ? `${Math.round((modelProgress.loaded / modelProgress.total) * 100)}% (${(
                      modelProgress.loaded / 1e6
                    ).toFixed(1)} MB)`
                  : ''}
              </span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{
                  width: `${
                    modelProgress.total > 0
                      ? Math.min(100, (modelProgress.loaded / modelProgress.total) * 100)
                      : 30
                  }%`,
                  background: 'var(--amber-peak)',
                }}
              />
            </div>
          </div>
        )}

        <div className="progress-track">
          <div
            className="progress-fill"
            style={{
              width: `${
                pipelineProgress
                  ? pipelineProgress.percent
                  : session.status === 'completed'
                    ? 100
                    : 0
              }%`,
            }}
          />
        </div>

        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            gap: 12,
            marginTop: 8,
            fontSize: 12.5,
            color: 'var(--ink-secondary)',
            flexWrap: 'wrap',
          }}
        >
          <span className="mono">
            {pipelineProgress
              ? `${t(lang, 'currentClip')} #${pipelineProgress.clipIndex + 1}/${
                  pipelineProgress.clipTotal
                } • ${formatDurationHms(pipelineProgress.stitchedTimeSec)} / ${formatDurationHms(
                  pipelineProgress.totalDurationSec,
                )} (${pipelineProgress.percent.toFixed(1)}%)`
              : session.status === 'completed'
                ? lang === 'zh-HK'
                  ? '分析已完成 (100%)'
                  : 'Analysis Completed (100%)'
                : allFilesAttached
                  ? lang === 'zh-HK'
                    ? '準備就緒，點擊「開始分析影片」即開始本機推論'
                    : 'Ready to run local browser inference'
                  : lang === 'zh-HK'
                    ? '提示：此專案目前未掛載本機影片檔案（如需分析請先在步驟 1 選擇影片）'
                    : 'Attach video clip(s) in Step 1 to run analysis'}
          </span>

          {pipelineProgress && (
            <span className="mono">
              {t(lang, 'speedFps')}: <strong>{pipelineProgress.processingFps.toFixed(1)} fps</strong> •{' '}
              {t(lang, 'etaLabel')}: <strong>{formatDurationHms(pipelineProgress.etaSec)}</strong>
            </span>
          )}
        </div>
      </section>

      {/* Live 11-Class Counter Strip */}
      <section className="surface-card">
        <div className="card-header">
          <h2 className="card-title">{t(lang, 'liveCountsTitle')}</h2>
          <span className="badge badge-navy tabular">
            {lang === 'zh-HK' ? '累計總事件' : 'Total Events'}: {activeEvents.length}
          </span>
        </div>
        <div className="class-strip">
          {HK_CLASSES.map((c) => (
            <div key={c.id} className="class-stat-chip">
              <div className="class-stat-head">
                <span>{lang === 'zh-HK' ? c.shortZh : c.code}</span>
                <span className="class-stat-dot" style={{ background: c.color }} />
              </div>
              <span className="class-stat-val tabular">{countsByClass[c.id] || 0}</span>
            </div>
          ))}
        </div>
      </section>

      <OverlayVideoPlayer
        lang={lang}
        session={session}
        clipFiles={clipFiles}
        isAnalyzing={isRunning}
        livePreviewCanvasRef={livePreviewCanvasRef}
        liveOverlayBoxes={pipelineProgress?.overlayBoxes || []}
        liveCameraOffset={pipelineProgress?.cameraOffset}
        trajectories={trajectories}
        seekRequest={seekRequest}
      />
    </div>
  )
}
