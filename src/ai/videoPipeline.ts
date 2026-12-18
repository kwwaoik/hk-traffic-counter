import {
  putCrops,
  putEvents,
  putTrajectories,
  saveSession,
} from '../storage/db'
import type {
  CameraOffsetSample,
  CountEvent,
  FingerprintExemplar,
  InferenceBackend,
  LocalCropRecord,
  SurveySession,
  TrackOverlayBox,
  TrajectoryFrameSample,
} from '../types/survey'

export interface PipelineProgress {
  clipIndex: number
  clipTotal: number
  clipTimeSec: number
  stitchedTimeSec: number
  totalDurationSec: number
  percent: number
  processingFps: number
  etaSec: number
  overlayBoxes: TrackOverlayBox[]
  cameraOffset?: CameraOffsetSample
}

export interface ModelLoadProgress {
  model: string
  loaded: number
  total: number
  stage: 'downloading' | 'initializing'
}

export interface PipelineCallbacks {
  onModelProgress?: (p: ModelLoadProgress) => void
  onModelsReady?: (info: {
    backend: InferenceBackend
    wasmThreads: number
    yoloVariant: string
  }) => void
  onFrameProgress?: (p: PipelineProgress) => void
  onNewEvents?: (events: CountEvent[], crops: LocalCropRecord[]) => void
  onCheckpoint?: (session: SurveySession) => void
  onComplete?: (session: SurveySession) => void
  onError?: (message: string) => void
}

interface WorkerFrameOutput {
  overlayBoxes: TrackOverlayBox[]
  cameraOffset?: CameraOffsetSample
  newEvents: CountEvent[]
  newCrops: LocalCropRecord[]
}

function waitForVideoMetadata(video: HTMLVideoElement): Promise<void> {
  if (video.readyState >= 1) return Promise.resolve()
  return new Promise((resolve, reject) => {
    const onMeta = () => {
      cleanup()
      resolve()
    }
    const onErr = () => {
      cleanup()
      reject(new Error('無法讀取影片中繼資料，請確認檔案為瀏覽器支援的 MP4 / MOV / WebM 格式'))
    }
    const cleanup = () => {
      video.removeEventListener('loadedmetadata', onMeta)
      video.removeEventListener('error', onErr)
    }
    video.addEventListener('loadedmetadata', onMeta)
    video.addEventListener('error', onErr)
  })
}

function waitForVideoData(video: HTMLVideoElement): Promise<void> {
  if (video.readyState >= 2) return Promise.resolve()
  return new Promise((resolve) => {
    const done = () => {
      window.clearTimeout(timer)
      video.removeEventListener('loadeddata', done)
      video.removeEventListener('canplay', done)
      video.removeEventListener('error', done)
      resolve()
    }
    const timer = window.setTimeout(done, 4000)
    video.addEventListener('loadeddata', done)
    video.addEventListener('canplay', done)
    video.addEventListener('error', done)
  })
}

async function seekVideo(video: HTMLVideoElement, targetSec: number): Promise<void> {
  const clamped = Math.max(0, Math.min(targetSec, Math.max(0, video.duration - 0.02)))
  if (Math.abs(video.currentTime - clamped) < 0.005) {
    await waitForVideoData(video)
    return
  }
  await new Promise<void>((resolve, reject) => {
    const onSeeked = () => {
      cleanup()
      resolve()
    }
    const onErr = () => {
      cleanup()
      reject(new Error(`影片跳轉失敗 (${clamped.toFixed(2)}s)`))
    }
    const timer = window.setTimeout(() => {
      cleanup()
      resolve()
    }, 4000)
    const cleanup = () => {
      window.clearTimeout(timer)
      video.removeEventListener('seeked', onSeeked)
      video.removeEventListener('error', onErr)
    }
    video.addEventListener('seeked', onSeeked)
    video.addEventListener('error', onErr)
    video.currentTime = clamped
  })
  await waitForVideoData(video)
}

async function captureResizedBitmap(video: HTMLVideoElement): Promise<ImageBitmap> {
  const vw = video.videoWidth || 960
  if (vw > 960) {
    try {
      return await createImageBitmap(video, {
        resizeWidth: 960,
        resizeQuality: 'low',
      })
    } catch {
      return createImageBitmap(video)
    }
  }
  return createImageBitmap(video)
}

/**
 * Grab the next frame at or after `targetTimeSec` using sequential video playback +
 * requestVideoFrameCallback, avoiding expensive H.264 GOP re-seeks.
 * Returns null when clip ends or if sequential playback stalls/unavailable (caller falls back to seek).
 */
function grabNextFrameSequential(
  video: HTMLVideoElement,
  targetTimeSec: number,
  clipDur: number,
  playbackRate: number,
  shouldAbort: () => boolean,
): Promise<{ timeSec: number; bitmap: ImageBitmap } | 'fallback' | 'ended'> {
  type RvfcVideo = HTMLVideoElement & {
    requestVideoFrameCallback?: (
      cb: (now: number, meta: { mediaTime: number }) => void,
    ) => number
    cancelVideoFrameCallback?: (id: number) => void
  }

  const rvfcVideo = video as RvfcVideo
  if (typeof rvfcVideo.requestVideoFrameCallback !== 'function') {
    return Promise.resolve('fallback')
  }

  return new Promise((resolve) => {
    let settled = false
    let cbId = 0
    let stallTimer = 0

    const finish = (val: { timeSec: number; bitmap: ImageBitmap } | 'fallback' | 'ended') => {
      if (settled) return
      settled = true
      window.clearTimeout(stallTimer)
      video.removeEventListener('ended', onEnded)
      if (cbId && rvfcVideo.cancelVideoFrameCallback) {
        try {
          rvfcVideo.cancelVideoFrameCallback(cbId)
        } catch {
          // ignore
        }
      }
      resolve(val)
    }

    const onEnded = () => {
      video.pause()
      finish('ended')
    }

    const resetWatchdog = () => {
      window.clearTimeout(stallTimer)
      stallTimer = window.setTimeout(() => {
        video.pause()
        finish('fallback')
      }, 2800)
    }

    const onFrame = async (_now: number, meta: { mediaTime: number }) => {
      if (settled) return
      if (shouldAbort()) {
        video.pause()
        finish('ended')
        return
      }
      resetWatchdog()
      const t = meta.mediaTime
      if (t + 0.012 >= targetTimeSec || t >= clipDur - 0.04) {
        video.pause()
        try {
          const bitmap = await captureResizedBitmap(video)
          finish({ timeSec: t, bitmap })
        } catch {
          finish('fallback')
        }
      } else {
        cbId = rvfcVideo.requestVideoFrameCallback!(onFrame)
      }
    }

    video.addEventListener('ended', onEnded)
    try {
      video.playbackRate = playbackRate
    } catch {
      video.playbackRate = 2.0
    }
    cbId = rvfcVideo.requestVideoFrameCallback!(onFrame)
    resetWatchdog()
    video.play().catch(() => {
      video.pause()
      finish('fallback')
    })
  })
}

export async function readVideoMeta(file: File): Promise<{
  durationSec: number
  width: number
  height: number
}> {
  const url = URL.createObjectURL(file)
  const video = document.createElement('video')
  video.muted = true
  video.playsInline = true
  video.preload = 'metadata'
  video.src = url
  try {
    await waitForVideoMetadata(video)
    return {
      durationSec: Number.isFinite(video.duration) ? video.duration : 0,
      width: video.videoWidth || 1280,
      height: video.videoHeight || 720,
    }
  } finally {
    video.src = ''
    URL.revokeObjectURL(url)
  }
}

export class VideoAnalysisRunner {
  private worker: Worker | null = null
  private paused = false
  private stopped = false
  private wakeLock: WakeLockSentinel | null = null
  private pendingFrameResolve: ((res: WorkerFrameOutput) => void) | null = null
  private pendingFrameReject: ((err: Error) => void) | null = null

  private ensureWorker(callbacks: PipelineCallbacks): Worker {
    if (this.worker) return this.worker
    const worker = new Worker(new URL('./aiWorker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (ev: MessageEvent<{ type: string; payload?: unknown }>) => {
      const { type, payload } = ev.data
      if (type === 'MODEL_PROGRESS') {
        callbacks.onModelProgress?.(payload as ModelLoadProgress)
      } else if (type === 'MODELS_READY') {
        callbacks.onModelsReady?.(
          payload as { backend: InferenceBackend; wasmThreads: number; yoloVariant: string },
        )
      } else if (type === 'FRAME_RESULT') {
        this.pendingFrameResolve?.(payload as WorkerFrameOutput)
        this.pendingFrameResolve = null
        this.pendingFrameReject = null
      } else if (type === 'ERROR') {
        const msg = (payload as { message?: string })?.message || 'Worker unknown error'
        this.pendingFrameReject?.(new Error(msg))
        this.pendingFrameResolve = null
        this.pendingFrameReject = null
        callbacks.onError?.(msg)
      }
    }
    worker.onerror = (err) => {
      const msg = err.message || 'AI Worker 發生異常錯誤'
      this.pendingFrameReject?.(new Error(msg))
      this.pendingFrameResolve = null
      this.pendingFrameReject = null
      callbacks.onError?.(msg)
    }
    this.worker = worker
    return worker
  }

  async initModels(
    session: SurveySession,
    bank: FingerprintExemplar[],
    callbacks: PipelineCallbacks,
  ): Promise<{ backend: InferenceBackend; wasmThreads: number; yoloVariant: string }> {
    const worker = this.ensureWorker(callbacks)
    const baseUrl = new URL('./', window.location.href).href
    return new Promise((resolve, reject) => {
      const prevHandler = worker.onmessage
      worker.onmessage = (ev: MessageEvent<{ type: string; payload?: unknown }>) => {
        prevHandler?.call(worker, ev)
        if (ev.data.type === 'MODELS_READY') {
          worker.onmessage = prevHandler
          resolve(
            ev.data.payload as {
              backend: InferenceBackend
              wasmThreads: number
              yoloVariant: string
            },
          )
        } else if (ev.data.type === 'ERROR') {
          worker.onmessage = prevHandler
          reject(new Error((ev.data.payload as { message?: string })?.message || 'Model load failed'))
        }
      }
      worker.postMessage({
        type: 'INIT_MODELS',
        payload: {
          baseUrl,
          yoloVariant: session.yoloVariant,
          yoloConfThreshold: session.yoloConfThreshold,
          confidenceThreshold: session.confidenceThreshold,
          stabilizeCamera: session.stabilizeCamera ?? true,
          coarseOnlyFastMode: session.coarseOnlyFastMode ?? false,
          lines: session.lines,
          wholeFrameFallback: session.wholeFrameFallback,
          bank,
        },
      })
    })
  }

  pause() {
    this.paused = true
  }

  resume() {
    this.paused = false
  }

  stop() {
    this.stopped = true
    this.paused = false
  }

  dispose() {
    this.stop()
    this.releaseWakeLock()
    this.worker?.terminate()
    this.worker = null
  }

  private async requestWakeLock() {
    try {
      if ('wakeLock' in navigator) {
        this.wakeLock = await navigator.wakeLock.request('screen')
      }
    } catch {
      // Ignore
    }
  }

  private async releaseWakeLock() {
    try {
      await this.wakeLock?.release()
    } catch {
      // Ignore
    }
    this.wakeLock = null
  }

  private processFrameInWorker(
    worker: Worker,
    bitmap: ImageBitmap,
    clipIndex: number,
    clipTimeSec: number,
    stitchedTimeSec: number,
    realTimestampMs: number,
    frameIndex: number,
  ): Promise<WorkerFrameOutput> {
    return new Promise((resolve, reject) => {
      this.pendingFrameResolve = resolve
      this.pendingFrameReject = reject
      worker.postMessage(
        {
          type: 'PROCESS_FRAME',
          payload: {
            bitmap,
            clipIndex,
            clipTimeSec,
            stitchedTimeSec,
            realTimestampMs,
            frameIndex,
          },
        },
        [bitmap],
      )
    })
  }

  async run(params: {
    session: SurveySession
    clipFiles: Map<string, File>
    bank: FingerprintExemplar[]
    resumeFromCheckpoint?: boolean
    getPreviewCanvas?: () => HTMLCanvasElement | null
    callbacks: PipelineCallbacks
  }): Promise<SurveySession> {
    const { session, clipFiles, bank, resumeFromCheckpoint, getPreviewCanvas, callbacks } = params
    this.paused = false
    this.stopped = false

    await this.requestWakeLock()

    let hiddenHost: HTMLDivElement | null = null
    try {
      const worker = this.ensureWorker(callbacks)
      await this.initModels(session, bank, callbacks)

      const startClipIdx = resumeFromCheckpoint && session.checkpoint ? session.checkpoint.clipIndex : 0
      const startTimeInClip = resumeFromCheckpoint && session.checkpoint ? session.checkpoint.videoTimeSec : 0
      let processedFrames = resumeFromCheckpoint && session.checkpoint ? session.checkpoint.processedFrames : 0

      worker.postMessage({
        type: 'START_SESSION',
        payload: {
          sessionId: session.id,
          lines: session.lines,
          wholeFrameFallback: session.wholeFrameFallback,
          yoloConfThreshold: session.yoloConfThreshold,
          confidenceThreshold: session.confidenceThreshold,
          stabilizeCamera: session.stabilizeCamera ?? true,
          coarseOnlyFastMode: session.coarseOnlyFastMode ?? false,
          bank,
          startTrackId: processedFrames + 1,
        },
      })

      const totalDurationSec = session.clips.reduce((acc, c) => acc + c.durationSec, 0)
      const stepSec = 1 / session.sampleFps
      const seqPlaybackRate = stepSec >= 0.25 ? 2.0 : 1.5
      const startedWallMs = performance.now()
      let framesThisRun = 0
      let lastCheckpointSec = -1
      let pendingTrajectories: TrajectoryFrameSample[] = []
      const pendingDbFlushes: Array<Promise<void>> = []
      const hidePreview = session.hideLivePreview ?? false

      let currentSession: SurveySession = {
        ...session,
        status: 'running',
        updatedAt: Date.now(),
      }
      await saveSession(currentSession)

      hiddenHost = document.createElement('div')
      hiddenHost.style.cssText =
        'position:fixed;left:-4px;top:-4px;width:2px;height:2px;opacity:0.001;pointer-events:none;overflow:hidden;'
      const hiddenVideo = document.createElement('video')
      hiddenVideo.muted = true
      hiddenVideo.playsInline = true
      hiddenVideo.preload = 'auto'
      hiddenVideo.style.cssText = 'width:2px;height:2px;'
      hiddenHost.appendChild(hiddenVideo)
      document.body.appendChild(hiddenHost)

      for (let clipIdx = startClipIdx; clipIdx < currentSession.clips.length; clipIdx++) {
        if (this.stopped) break
        const clipMeta = currentSession.clips[clipIdx]
        const file = clipFiles.get(clipMeta.id)
        if (!file) {
          throw new Error(`找不到影片檔案「${clipMeta.name}」，請先重新掛載本機檔案`)
        }

        const clipUrl = URL.createObjectURL(file)
        hiddenVideo.src = clipUrl
        let useSequential = true

        try {
          await waitForVideoMetadata(hiddenVideo)
          const clipDur = Number.isFinite(hiddenVideo.duration)
            ? hiddenVideo.duration
            : clipMeta.durationSec
          let t = clipIdx === startClipIdx ? startTimeInClip : 0
          let framesInClip = 0
          if (t > 0.05) {
            await seekVideo(hiddenVideo, t)
          }

          while (t < clipDur - 0.02) {
            if (this.stopped) break
            while (this.paused && !this.stopped) {
              hiddenVideo.pause()
              if (currentSession.status !== 'paused') {
                currentSession = {
                  ...currentSession,
                  status: 'paused',
                  checkpoint: {
                    clipIndex: clipIdx,
                    videoTimeSec: t,
                    processedFrames,
                    savedAt: Date.now(),
                  },
                  updatedAt: Date.now(),
                }
                await saveSession(currentSession)
                callbacks.onCheckpoint?.(currentSession)
              }
              await new Promise((r) => setTimeout(r, 200))
            }
            if (this.stopped) break

            let frameTimeSec = t
            let bitmap: ImageBitmap | null = null

            if (useSequential && framesInClip > 0) {
              const seqRes = await grabNextFrameSequential(
                hiddenVideo,
                t,
                clipDur,
                seqPlaybackRate,
                () => this.stopped || this.paused,
              )
              if (seqRes === 'ended') {
                break
              } else if (seqRes === 'fallback') {
                useSequential = false
              } else if (seqRes.timeSec > t + stepSec * 1.25) {
                seqRes.bitmap.close()
                useSequential = false
              } else {
                frameTimeSec = seqRes.timeSec
                bitmap = seqRes.bitmap
              }
            }

            if (!bitmap) {
              await seekVideo(hiddenVideo, t)
              bitmap = await captureResizedBitmap(hiddenVideo)
              frameTimeSec = t
            }
            framesInClip++

            const previewCanvas = !hidePreview ? getPreviewCanvas?.() : null
            if (previewCanvas) {
              const pctx = previewCanvas.getContext('2d')
              if (pctx) {
                const pw = bitmap.width || 960
                const ph = bitmap.height || 540
                if (previewCanvas.width !== pw || previewCanvas.height !== ph) {
                  previewCanvas.width = pw
                  previewCanvas.height = ph
                }
                pctx.drawImage(bitmap, 0, 0, pw, ph)
              }
            }

            const stitchedTimeSec = clipMeta.offsetSec + frameTimeSec
            const realTimestampMs = currentSession.startTimeMs + Math.round(stitchedTimeSec * 1000)

            const res = await this.processFrameInWorker(
              worker,
              bitmap,
              clipIdx,
              frameTimeSec,
              stitchedTimeSec,
              realTimestampMs,
              processedFrames,
            )

            processedFrames++
            framesThisRun++

            if (res.newEvents.length > 0) {
              pendingDbFlushes.push(putEvents(res.newEvents))
              if (res.newCrops.length > 0) {
                pendingDbFlushes.push(putCrops(res.newCrops))
              }
              callbacks.onNewEvents?.(res.newEvents, res.newCrops)
            }

            pendingTrajectories.push({
              id: `${currentSession.id}_${clipIdx}_${Math.round(frameTimeSec * 10)}`,
              sessionId: currentSession.id,
              clipIndex: clipIdx,
              clipTimeSec: Number(frameTimeSec.toFixed(2)),
              boxes: res.overlayBoxes,
              cameraOffset: res.cameraOffset,
            })
            if (pendingTrajectories.length >= 25) {
              const batch = pendingTrajectories
              pendingTrajectories = []
              pendingDbFlushes.push(putTrajectories(batch))
            }

            const elapsedSec = Math.max(0.1, (performance.now() - startedWallMs) / 1000)
            const processingFps = framesThisRun / elapsedSec
            const remainingVideoSec = Math.max(0, totalDurationSec - stitchedTimeSec)
            const remainingFrames = remainingVideoSec * currentSession.sampleFps
            const etaSec = processingFps > 0.1 ? remainingFrames / processingFps : 0

            callbacks.onFrameProgress?.({
              clipIndex: clipIdx,
              clipTotal: currentSession.clips.length,
              clipTimeSec: frameTimeSec,
              stitchedTimeSec,
              totalDurationSec,
              percent:
                totalDurationSec > 0
                  ? Math.min(100, (stitchedTimeSec / totalDurationSec) * 100)
                  : 0,
              processingFps,
              etaSec,
              overlayBoxes: res.overlayBoxes,
              cameraOffset: res.cameraOffset,
            })

            if (Math.floor(stitchedTimeSec / 20) > lastCheckpointSec) {
              lastCheckpointSec = Math.floor(stitchedTimeSec / 20)
              currentSession = {
                ...currentSession,
                status: 'running',
                checkpoint: {
                  clipIndex: clipIdx,
                  videoTimeSec: frameTimeSec,
                  processedFrames,
                  savedAt: Date.now(),
                },
                updatedAt: Date.now(),
              }
              pendingDbFlushes.push(saveSession(currentSession))
              callbacks.onCheckpoint?.(currentSession)
            }

            t = frameTimeSec + stepSec
          }
        } finally {
          hiddenVideo.pause()
          hiddenVideo.src = ''
          URL.revokeObjectURL(clipUrl)
        }
      }

      if (pendingTrajectories.length > 0) {
        pendingDbFlushes.push(putTrajectories(pendingTrajectories))
        pendingTrajectories = []
      }
      await Promise.allSettled(pendingDbFlushes)

      currentSession = {
        ...currentSession,
        status: this.stopped ? 'paused' : 'completed',
        checkpoint: this.stopped ? currentSession.checkpoint : undefined,
        updatedAt: Date.now(),
      }
      await saveSession(currentSession)
      callbacks.onComplete?.(currentSession)
      return currentSession
    } finally {
      hiddenHost?.remove()
      await this.releaseWakeLock()
    }
  }
}
