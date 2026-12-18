import { useCallback, useEffect, useRef, useState } from 'react'
import { reclassifyUnreviewedEvents } from './ai/classifier'
import { selectMedoidEventIds } from './ai/clustering'
import {
  VideoAnalysisRunner,
  type ModelLoadProgress,
  type PipelineProgress,
} from './ai/videoPipeline'
import { AnalyzeWorkspace } from './components/AnalyzeWorkspace'
import { HeaderBar, type WorkspaceTab } from './components/HeaderBar'
import { ModelManagerModal } from './components/ModelManagerModal'
import type { ReplaySeekRequest } from './components/OverlayVideoPlayer'
import { ReportWorkspace } from './components/ReportWorkspace'
import { ReviewWorkspace } from './components/ReviewWorkspace'
import { SetupWorkspace } from './components/SetupWorkspace'
import {
  clearBankExemplars,
  clearSessionEventsAndTrajectories,
  deleteCameraPreset,
  deleteSessionAllData,
  getCropsBySession,
  getEventsBySession,
  getTrajectoriesBySession,
  listBankExemplars,
  listCameraPresets,
  listSessions,
  purgeCropsBySession,
  putBankExemplars,
  putEvents,
  saveCameraPreset,
  saveSession,
} from './storage/db'
import { getModelCacheStatus } from './storage/modelLoader'
import type {
  AppLang,
  CameraPreset,
  CountEvent,
  CrossingDirection,
  FingerprintExemplar,
  InferenceBackend,
  LocalCropRecord,
  SurveySession,
  TrajectoryFrameSample,
  VideoClipMeta,
} from './types/survey'
import { DEFAULT_PCU_FACTORS, HK_CLASS_MAP, type HkClassId } from './types/taxonomy'
import {
  fetchDefaultTeamBank,
  mergeFingerprintBanks,
  parseBankJson,
  serializeBankJson,
} from './utils/bankIO'
import { createDemoSurveySession } from './utils/demoData'
import { exportYoloDatasetZip } from './utils/yoloExport'

function recomputeClipOffsets(clips: VideoClipMeta[]): VideoClipMeta[] {
  let offset = 0
  return clips.map((c) => {
    const next = { ...c, offsetSec: Number(offset.toFixed(3)) }
    offset += c.durationSec
    return next
  })
}

function makeBlankSession(index = 1): SurveySession {
  const start = new Date()
  start.setHours(8, 0, 0, 0)
  return {
    id: `survey_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    name: `交通調查專案 #${index}`,
    location: '',
    surveyor: '',
    startTimeMs: start.getTime(),
    clips: [],
    lines: [],
    wholeFrameFallback: true,
    sampleFps: 5,
    yoloVariant: 'yolov10n',
    confidenceThreshold: 0.62,
    yoloConfThreshold: 0.28,
    stabilizeCamera: true,
    hideLivePreview: false,
    coarseOnlyFastMode: false,
    pcuFactors: { ...DEFAULT_PCU_FACTORS },
    status: 'draft',
    createdAt: Date.now(),
    updatedAt: Date.now(),
  }
}

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  window.setTimeout(() => URL.revokeObjectURL(url), 5000)
}

export function App() {
  const [lang, setLang] = useState<AppLang>('zh-HK')
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('setup')
  const [sessions, setSessions] = useState<SurveySession[]>([])
  const [activeSessionId, setActiveSessionId] = useState<string>('')
  const [events, setEvents] = useState<CountEvent[]>([])
  const [crops, setCrops] = useState<LocalCropRecord[]>([])
  const [trajectories, setTrajectories] = useState<TrajectoryFrameSample[]>([])
  const [bank, setBank] = useState<FingerprintExemplar[]>([])
  const [presets, setPresets] = useState<CameraPreset[]>([])
  const [clipFiles, setClipFiles] = useState<Map<string, File>>(new Map())

  const [modelModalOpen, setModelModalOpen] = useState(false)
  const [modelsCachedReady, setModelsCachedReady] = useState(false)
  const [backend, setBackend] = useState<InferenceBackend | null>(null)
  const [wasmThreads, setWasmThreads] = useState<number>(1)
  const [modelsLoaded, setModelsLoaded] = useState(false)

  const [isRunning, setIsRunning] = useState(false)
  const [isPaused, setIsPaused] = useState(false)
  const [modelProgress, setModelProgress] = useState<ModelLoadProgress | null>(null)
  const [pipelineProgress, setPipelineProgress] = useState<PipelineProgress | null>(null)
  const [errorMessage, setErrorMessage] = useState('')
  const [lastRescoreBanner, setLastRescoreBanner] = useState('')
  const [seekRequest, setSeekRequest] = useState<ReplaySeekRequest | null>(null)

  const runnerRef = useRef<VideoAnalysisRunner | null>(null)
  const livePreviewCanvasRef = useRef<HTMLCanvasElement | null>(null)

  const refreshModelCacheFlag = useCallback(async () => {
    const status = await getModelCacheStatus()
    const yoloReady = status.some((s) => s.file === 'yolov10n.onnx' && s.source !== 'not-cached')
    const siglipReady = status.some((s) => s.file === 'siglip2_p32_vision.onnx' && s.source !== 'not-cached')
    setModelsCachedReady(yoloReady && siglipReady)
  }, [])

  const loadSessionChildren = useCallback(async (sessionId: string) => {
    const [evs, crps, trs] = await Promise.all([
      getEventsBySession(sessionId),
      getCropsBySession(sessionId),
      getTrajectoriesBySession(sessionId),
    ])
    setEvents(evs)
    setCrops(crps)
    setTrajectories(trs)
  }, [])

  useEffect(() => {
    let mounted = true
    ;(async () => {
      let existingSessions = await listSessions()
      if (existingSessions.length === 0) {
        const blank = makeBlankSession(1)
        await saveSession(blank)
        existingSessions = [blank]
      }

      let storedBank = await listBankExemplars()
      const LOCAL_BANK_SCHEMA_VERSION = 'siglip2-base-patch32-256-v31'
      try {
        const storedEnc = localStorage.getItem('hk_traffic_bank_encoder')
        if (storedEnc !== LOCAL_BANK_SCHEMA_VERSION) {
          if (storedBank.length > 0) {
            await clearBankExemplars()
            storedBank = []
          }
          localStorage.setItem('hk_traffic_bank_encoder', LOCAL_BANK_SCHEMA_VERSION)
        }
      } catch {
        // Ignore storage restrictions
      }
      if (storedBank.length === 0) {
        const def = await fetchDefaultTeamBank()
        if (def && def.exemplars.length > 0) {
          await putBankExemplars(def.exemplars)
          storedBank = def.exemplars
        }
      }

      const storedPresets = await listCameraPresets()

      if (!mounted) return
      setSessions(existingSessions)
      setActiveSessionId(existingSessions[0].id)
      setBank(storedBank)
      setPresets(storedPresets)
      await loadSessionChildren(existingSessions[0].id)
      await refreshModelCacheFlag()
    })()

    return () => {
      mounted = false
      runnerRef.current?.dispose()
    }
  }, [loadSessionChildren, refreshModelCacheFlag])

  const activeSession =
    sessions.find((s) => s.id === activeSessionId) || sessions[0] || makeBlankSession(1)

  const handleUpdateSession = useCallback(async (updated: SurveySession) => {
    const next = { ...updated, updatedAt: Date.now() }
    setSessions((prev) => prev.map((s) => (s.id === next.id ? next : s)))
    await saveSession(next)
  }, [])

  const handleSelectSession = async (id: string) => {
    if (isRunning) return
    setActiveSessionId(id)
    setPipelineProgress(null)
    setErrorMessage('')
    setLastRescoreBanner('')
    await loadSessionChildren(id)
  }

  const handleCreateSession = async () => {
    if (isRunning) return
    const blank = makeBlankSession(sessions.length + 1)
    await saveSession(blank)
    setSessions((prev) => [blank, ...prev])
    setActiveSessionId(blank.id)
    setEvents([])
    setCrops([])
    setTrajectories([])
    setPipelineProgress(null)
    setActiveTab('setup')
  }

  const handleDeleteSession = async (id: string) => {
    if (isRunning || sessions.length <= 1) return
    await deleteSessionAllData(id)
    const rem = sessions.filter((s) => s.id !== id)
    setSessions(rem)
    if (activeSessionId === id && rem[0]) {
      setActiveSessionId(rem[0].id)
      await loadSessionChildren(rem[0].id)
    }
  }

  const handleLoadDemo = async () => {
    if (isRunning) return
    const demo = await createDemoSurveySession()
    const all = await listSessions()
    setSessions(all)
    setActiveSessionId(demo.session.id)
    setEvents(demo.events)
    setCrops(demo.crops)
    setTrajectories([])
    setLastRescoreBanner('')
    setActiveTab('report')
  }

  const handleAttachClipFiles = async (
    added: Array<{ meta: VideoClipMeta; file: File }>,
    replaceClipId?: string,
  ) => {
    setClipFiles((prev) => {
      const next = new Map(prev)
      for (const item of added) {
        next.set(item.meta.id, item.file)
      }
      return next
    })

    let nextClips: VideoClipMeta[]
    if (replaceClipId && added[0]) {
      nextClips = activeSession.clips.map((c) =>
        c.id === replaceClipId
          ? {
              ...added[0].meta,
              id: replaceClipId,
            }
          : c,
      )
    } else {
      nextClips = [...activeSession.clips, ...added.map((a) => a.meta)]
    }
    await handleUpdateSession({
      ...activeSession,
      clips: recomputeClipOffsets(nextClips),
    })
  }

  const handleRemoveClip = async (clipId: string) => {
    const nextClips = recomputeClipOffsets(activeSession.clips.filter((c) => c.id !== clipId))
    setClipFiles((prev) => {
      const next = new Map(prev)
      next.delete(clipId)
      return next
    })
    await handleUpdateSession({ ...activeSession, clips: nextClips })
  }

  const handleMoveClip = async (clipId: string, dir: -1 | 1) => {
    const idx = activeSession.clips.findIndex((c) => c.id === clipId)
    const target = idx + dir
    if (idx < 0 || target < 0 || target >= activeSession.clips.length) return
    const copy = [...activeSession.clips]
    const tmp = copy[idx]
    copy[idx] = copy[target]
    copy[target] = tmp
    await handleUpdateSession({ ...activeSession, clips: recomputeClipOffsets(copy) })
  }

  const handleSavePreset = async (name: string) => {
    const preset: CameraPreset = {
      id: `preset_${Date.now()}`,
      name,
      lines: activeSession.lines,
      wholeFrameFallback: activeSession.wholeFrameFallback,
      createdAt: Date.now(),
    }
    await saveCameraPreset(preset)
    setPresets((prev) => [preset, ...prev])
  }

  const handleLoadPreset = async (presetId: string) => {
    const preset = presets.find((p) => p.id === presetId)
    if (!preset) return
    const clonedLines = preset.lines.map((l) => ({
      ...l,
      id: `line_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    }))
    await handleUpdateSession({
      ...activeSession,
      lines: clonedLines,
      wholeFrameFallback: preset.wholeFrameFallback,
    })
  }

  const handleDeletePreset = async (presetId: string) => {
    await deleteCameraPreset(presetId)
    setPresets((prev) => prev.filter((p) => p.id !== presetId))
  }

  const handleStartAnalysis = async (resumeFromCheckpoint: boolean) => {
    setErrorMessage('')
    setIsRunning(true)
    setIsPaused(false)

    if (!resumeFromCheckpoint) {
      await clearSessionEventsAndTrajectories(activeSession.id)
      setEvents([])
      setCrops([])
      setTrajectories([])
    }

    if (!runnerRef.current) {
      runnerRef.current = new VideoAnalysisRunner()
    }

    try {
      const finishedSession = await runnerRef.current.run({
        session: activeSession,
        clipFiles,
        bank,
        resumeFromCheckpoint,
        getPreviewCanvas: () => livePreviewCanvasRef.current,
        callbacks: {
          onModelProgress: (p) => setModelProgress(p),
          onModelsReady: (info) => {
            setModelProgress(null)
            setBackend(info.backend)
            setWasmThreads(info.wasmThreads)
            setModelsLoaded(true)
            refreshModelCacheFlag()
          },
          onFrameProgress: (p) => setPipelineProgress(p),
          onNewEvents: (newEvs, newCrps) => {
            setEvents((prev) => [...prev, ...newEvs])
            if (newCrps.length > 0) setCrops((prev) => [...prev, ...newCrps])
          },
          onCheckpoint: (s) => {
            setSessions((prev) => prev.map((x) => (x.id === s.id ? s : x)))
          },
          onComplete: async (s) => {
            setSessions((prev) => prev.map((x) => (x.id === s.id ? s : x)))
            const trs = await getTrajectoriesBySession(s.id)
            setTrajectories(trs)
          },
          onError: (msg) => setErrorMessage(msg),
        },
      })
      setSessions((prev) => prev.map((x) => (x.id === finishedSession.id ? finishedSession : x)))
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err))
    } finally {
      setIsRunning(false)
      setIsPaused(false)
      setModelProgress(null)
    }
  }

  const applyBankAndRescore = async (
    currentEvents: CountEvent[],
    newExemplars: FingerprintExemplar[],
    labelDesc: string,
  ) => {
    const mergeRes = mergeFingerprintBanks(bank, newExemplars)
    let nextBank = bank
    if (mergeRes.added.length > 0) {
      await putBankExemplars(mergeRes.added)
      nextBank = mergeRes.merged
      setBank(nextBank)
    }

    const rescore = reclassifyUnreviewedEvents(
      currentEvents,
      nextBank,
      activeSession.confidenceThreshold,
    )
    const modified = rescore.updatedEvents.filter((ev, idx) => ev !== currentEvents[idx])
    if (modified.length > 0) {
      await putEvents(modified)
    }
    setEvents(rescore.updatedEvents)

    const remainingPending = rescore.updatedEvents.filter(
      (e) => !e.deleted && !e.reviewed && e.needsReview,
    ).length
    const msg =
      lang === 'zh-HK'
        ? `已將 ${mergeRes.added.length} 個「${labelDesc}」指紋特徵寫入指紋庫；即時重算其餘待覆核車輛：更新 ${rescore.changedCount} 架、自動確認相似目標 ${rescore.newlyConfirmedCount} 架（已移至「抽查與誤差修正」，尚餘 ${remainingPending} 架待覆核）。`
        : `Learned ${mergeRes.added.length} "${labelDesc}" exemplars; re-scored remaining items (${rescore.changedCount} updated, ${rescore.newlyConfirmedCount} auto-confirmed to QA table, ${remainingPending} remaining).`
    setLastRescoreBanner(msg)
  }

  const handleBatchConfirm = async (eventIds: string[], classId: HkClassId) => {
    const idSet = new Set(eventIds)
    const confirmedEvents = events.filter((e) => idSet.has(e.id))
    const nextEvents = events.map((e) =>
      idSet.has(e.id)
        ? {
            ...e,
            classId,
            confidence: 1,
            margin: 1,
            needsReview: false,
            reviewed: true,
            source: 'reviewed' as const,
          }
        : e,
    )
    await putEvents(nextEvents.filter((e) => idSet.has(e.id)))

    const medoidIds = new Set(selectMedoidEventIds(confirmedEvents, 3))
    const newExemplars: FingerprintExemplar[] = confirmedEvents
      .filter((e) => medoidIds.has(e.id) && e.embedding && e.embedding.length > 0)
      .map((e) => ({
        id: `ex_${Date.now()}_${e.id}`,
        classId,
        embedding: e.embedding!,
        yoloClass: e.yoloClass,
        sourceLabel: activeSession.name,
        createdAt: Date.now(),
      }))

    const meta = HK_CLASS_MAP[classId]
    await applyBankAndRescore(nextEvents, newExemplars, lang === 'zh-HK' ? meta.nameZh : meta.code)
  }

  const handleUpdateEventClass = async (
    eventId: string,
    newClass: HkClassId,
    teachBank: boolean,
  ) => {
    const target = events.find((e) => e.id === eventId)
    if (!target) return
    const updatedEv: CountEvent = {
      ...target,
      classId: newClass,
      confidence: 1,
      margin: 1,
      needsReview: false,
      reviewed: true,
      source: 'reviewed',
    }
    const nextEvents = events.map((e) => (e.id === eventId ? updatedEv : e))
    await putEvents([updatedEv])

    if (teachBank && target.embedding && target.embedding.length > 0) {
      const ex: FingerprintExemplar = {
        id: `ex_${Date.now()}_${target.id}`,
        classId: newClass,
        embedding: target.embedding,
        yoloClass: target.yoloClass,
        sourceLabel: activeSession.name,
        createdAt: Date.now(),
      }
      const meta = HK_CLASS_MAP[newClass]
      await applyBankAndRescore(nextEvents, [ex], lang === 'zh-HK' ? meta.nameZh : meta.code)
    } else {
      setEvents(nextEvents)
    }
  }

  const handleToggleDeleteEvent = async (eventId: string) => {
    const target = events.find((e) => e.id === eventId)
    if (!target) return
    const updated: CountEvent = { ...target, deleted: !target.deleted }
    await putEvents([updated])
    setEvents((prev) => prev.map((e) => (e.id === eventId ? updated : e)))
  }

  const handleAddManualEvent = async (payload: {
    lineId: string
    direction: CrossingDirection
    classId: HkClassId
    realTimestampMs: number
  }) => {
    const line = activeSession.lines.find((l) => l.id === payload.lineId)
    const dirLabel =
      payload.direction === 'WHOLE'
        ? '全畫面'
        : payload.direction === 'AB'
          ? line?.dirABLabel || 'A→B'
          : line?.dirBALabel || 'B→A'
    const stitchedSec = Math.max(0, (payload.realTimestampMs - activeSession.startTimeMs) / 1000)

    const newEv: CountEvent = {
      id: `manual_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      sessionId: activeSession.id,
      clipIndex: 0,
      clipTimeSec: stitchedSec,
      stitchedTimeSec: stitchedSec,
      realTimestampMs: payload.realTimestampMs,
      lineId: payload.lineId,
      lineName: line?.name || '全畫面計數 (Whole Frame)',
      direction: payload.direction,
      directionLabel: dirLabel,
      trackId: 0,
      classId: payload.classId,
      yoloClass: payload.classId === 'Ped' ? 'person' : 'car',
      yoloConfidence: 1,
      confidence: 1,
      margin: 1,
      needsReview: false,
      reviewed: true,
      deleted: false,
      source: 'manual',
      bbox: { x1: 0, y1: 0, x2: 0, y2: 0 },
      createdAt: Date.now(),
    }
    await putEvents([newEv])
    setEvents((prev) =>
      [...prev, newEv].sort((a, b) => a.stitchedTimeSec - b.stitchedTimeSec),
    )
  }

  const handleJumpToEvent = (ev: CountEvent) => {
    setSeekRequest({
      clipIndex: ev.clipIndex,
      clipTimeSec: ev.clipTimeSec,
      nonce: Date.now(),
    })
    setActiveTab('analyze')
  }

  const handleExportBank = () => {
    const json = serializeBankJson(bank, `${activeSession.location || 'HK'} 團隊車種指紋庫`)
    triggerDownload(
      new Blob([json], { type: 'application/json' }),
      `hk_traffic_bank_${new Date().toISOString().slice(0, 10)}.hkbank.json`,
    )
  }

  const handleImportBankFile = async (file: File) => {
    try {
      const text = await file.text()
      const parsed = parseBankJson(text)
      const mergeRes = mergeFingerprintBanks(bank, parsed.exemplars)
      if (mergeRes.added.length > 0) {
        await putBankExemplars(mergeRes.added)
        setBank(mergeRes.merged)
      }
      const rescore = reclassifyUnreviewedEvents(
        events,
        mergeRes.merged,
        activeSession.confidenceThreshold,
      )
      const modified = rescore.updatedEvents.filter((ev, idx) => ev !== events[idx])
      if (modified.length > 0) {
        await putEvents(modified)
      }
      setEvents(rescore.updatedEvents)
      setLastRescoreBanner(
        lang === 'zh-HK'
          ? `已匯入並合併 ${mergeRes.added.length} 筆團隊指紋（跳過重複 ${mergeRes.skippedCount} 筆），並即時重算更新 ${rescore.changedCount} 筆待覆核車輛。`
          : `Merged ${mergeRes.added.length} exemplars (${mergeRes.skippedCount} duplicates skipped) and re-scored ${rescore.changedCount} items.`,
      )
    } catch (err) {
      setLastRescoreBanner(err instanceof Error ? err.message : String(err))
    }
  }

  const handleResetBank = async () => {
    await clearBankExemplars()
    setBank([])
    const rescore = reclassifyUnreviewedEvents(
      events,
      [],
      activeSession.confidenceThreshold,
      true,
    )
    const modified = rescore.updatedEvents.filter((ev, idx) => ev !== events[idx])
    if (modified.length > 0) {
      await putEvents(modified)
    }
    setEvents(rescore.updatedEvents)
    setLastRescoreBanner(
      lang === 'zh-HK'
        ? `已重設指紋庫，並將 ${rescore.changedCount} 筆未手動覆核的 AI 車輛還原為 Zero-shot 初始判斷。`
        : `Reset fingerprint bank and restored ${rescore.changedCount} unreviewed AI events to zero-shot predictions.`,
    )
  }

  const handleExportYoloZip = async () => {
    const bytes = await exportYoloDatasetZip(activeSession, events, crops)
    triggerDownload(
      new Blob([bytes.buffer as ArrayBuffer], { type: 'application/zip' }),
      `hk_yolo_dataset_${activeSession.id.slice(0, 16)}.zip`,
    )
  }

  const handlePurgeCrops = async () => {
    await purgeCropsBySession(activeSession.id)
    setCrops([])
  }

  const pendingReviewCount = events.filter((e) => !e.deleted && e.needsReview && !e.reviewed).length

  return (
    <div className="app-shell">
      <HeaderBar
        lang={lang}
        onToggleLang={() => setLang((l) => (l === 'zh-HK' ? 'en' : 'zh-HK'))}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        sessions={sessions}
        activeSession={activeSession}
        onSelectSession={handleSelectSession}
        onCreateSession={handleCreateSession}
        onDeleteSession={handleDeleteSession}
        onLoadDemo={handleLoadDemo}
        onOpenModels={() => setModelModalOpen(true)}
        backend={backend}
        wasmThreads={wasmThreads}
        modelsReady={modelsLoaded || modelsCachedReady}
        pendingReviewCount={pendingReviewCount}
      />

      <main className="main-workspace">
        {activeTab === 'setup' && (
          <SetupWorkspace
            lang={lang}
            session={activeSession}
            clipFiles={clipFiles}
            presets={presets}
            onUpdateSession={handleUpdateSession}
            onAttachClipFiles={handleAttachClipFiles}
            onRemoveClip={handleRemoveClip}
            onMoveClip={handleMoveClip}
            onSavePreset={handleSavePreset}
            onLoadPreset={handleLoadPreset}
            onDeletePreset={handleDeletePreset}
            onProceedToAnalyze={() => setActiveTab('analyze')}
          />
        )}

        {activeTab === 'analyze' && (
          <AnalyzeWorkspace
            lang={lang}
            session={activeSession}
            clipFiles={clipFiles}
            events={events}
            trajectories={trajectories}
            isRunning={isRunning}
            isPaused={isPaused}
            modelProgress={modelProgress}
            pipelineProgress={pipelineProgress}
            errorMessage={errorMessage}
            livePreviewCanvasRef={livePreviewCanvasRef}
            seekRequest={seekRequest}
            onStart={handleStartAnalysis}
            onPause={() => {
              runnerRef.current?.pause()
              setIsPaused(true)
            }}
            onResume={() => {
              runnerRef.current?.resume()
              setIsPaused(false)
            }}
            onStop={() => {
              runnerRef.current?.stop()
              setIsPaused(false)
            }}
            onOpenModels={() => setModelModalOpen(true)}
          />
        )}

        {activeTab === 'review' && (
          <ReviewWorkspace
            lang={lang}
            session={activeSession}
            events={events}
            crops={crops}
            bank={bank}
            lastRescoreBanner={lastRescoreBanner}
            onBatchConfirm={handleBatchConfirm}
            onUpdateEventClass={handleUpdateEventClass}
            onToggleDeleteEvent={handleToggleDeleteEvent}
            onAddManualEvent={handleAddManualEvent}
            onJumpToEvent={handleJumpToEvent}
            onExportBank={handleExportBank}
            onImportBankFile={handleImportBankFile}
            onResetBank={handleResetBank}
            onExportYoloZip={handleExportYoloZip}
            onPurgeCrops={handlePurgeCrops}
          />
        )}

        {activeTab === 'report' && (
          <ReportWorkspace
            lang={lang}
            session={activeSession}
            events={events}
            onUpdatePcuFactors={(pcuFactors) =>
              handleUpdateSession({ ...activeSession, pcuFactors })
            }
          />
        )}
      </main>

      <ModelManagerModal
        lang={lang}
        open={modelModalOpen}
        onClose={() => setModelModalOpen(false)}
        onStatusChanged={refreshModelCacheFlag}
      />
    </div>
  )
}

export default App
