/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web'
import { loadModelBuffer } from '../storage/modelLoader'
import type {
  BBoxNormalized,
  CountEvent,
  DetectionLine,
  FingerprintExemplar,
  InferenceBackend,
  LocalCropRecord,
  TrackOverlayBox,
  YoloModelVariant,
} from '../types/survey'
import { COCO_TRAFFIC_ID_MAP, type HkClassId, type YoloCoarseClass } from '../types/taxonomy'
import { ByteTracker, type ActiveTrack, type RawDetection } from './bytetrack'
import { averageEmbeddings, classifyWithHybridEngine, l2Normalize } from './classifier'
import { checkLineCrossing, lineMatchesYoloClass } from './geometry'
import { letterboxCropSiglip, letterboxYolo } from './preprocess'

interface InitModelsPayload {
  baseUrl: string
  yoloVariant: YoloModelVariant
  yoloConfThreshold: number
  confidenceThreshold: number
  lines: DetectionLine[]
  wholeFrameFallback: boolean
  bank: FingerprintExemplar[]
}

interface StartSessionPayload {
  sessionId: string
  lines: DetectionLine[]
  wholeFrameFallback: boolean
  yoloConfThreshold: number
  confidenceThreshold: number
  bank: FingerprintExemplar[]
  startTrackId?: number
}

interface ProcessFramePayload {
  bitmap: ImageBitmap
  clipIndex: number
  clipTimeSec: number
  stitchedTimeSec: number
  realTimestampMs: number
  frameIndex: number
}

type WorkerInMessage =
  | { type: 'INIT_MODELS'; payload: InitModelsPayload }
  | { type: 'START_SESSION'; payload: StartSessionPayload }
  | { type: 'UPDATE_CONFIG'; payload: Partial<StartSessionPayload> }
  | { type: 'PROCESS_FRAME'; payload: ProcessFramePayload }
  | { type: 'FLUSH_TRACKS' }
  | { type: 'RESET' }

interface TrackCandidateCrop {
  quality: number
  tensorData: Float32Array
  cropBlob: Blob
  bbox: BBoxNormalized
  clipIndex: number
  clipTimeSec: number
}

let yoloSession: ort.InferenceSession | null = null
let siglipSession: ort.InferenceSession | null = null
let loadedYoloVariant: YoloModelVariant | null = null
let activeBackend: InferenceBackend = 'wasm'

let sessionId = 'session'
let lines: DetectionLine[] = []
let wholeFrameFallback = false
let yoloConfThreshold = 0.28
let confidenceThreshold = 0.62
let bank: FingerprintExemplar[] = []

const tracker = new ByteTracker({ highThresh: 0.36, lowThresh: 0.16, maxLostFrames: 18 })
const trackCrops = new Map<number, TrackCandidateCrop[]>()
const trackFirstAnchor = new Map<number, { x: number; y: number }>()
const trackKnownClass = new Map<
  number,
  { classId: HkClassId; confidence: number; needsReview: boolean }
>()
const trackLastSampleTime = new Map<number, number>()
let eventSeq = 1

function postMsg(msg: unknown, transfer?: Transferable[]) {
  if (transfer && transfer.length > 0) {
    self.postMessage(msg, transfer)
  } else {
    self.postMessage(msg)
  }
}

function defaultHkForCoarse(yoloClass: YoloCoarseClass): HkClassId {
  switch (yoloClass) {
    case 'person':
      return 'Ped'
    case 'bicycle':
      return 'Cycle'
    case 'motorcycle':
      return 'MC'
    case 'bus':
      return 'DB'
    case 'truck':
      return 'MGV'
    default:
      return 'PC'
  }
}

async function createSessionWithFallback(
  modelBuffer: ArrayBuffer,
  preferWebGpu: boolean,
): Promise<{ session: ort.InferenceSession; backend: InferenceBackend }> {
  if (preferWebGpu) {
    try {
      const s = await ort.InferenceSession.create(modelBuffer, {
        executionProviders: ['webgpu'],
      })
      return { session: s, backend: 'webgpu' }
    } catch (err) {
      console.warn('[aiWorker] WebGPU session creation failed, falling back to WASM:', err)
    }
  }
  const s = await ort.InferenceSession.create(modelBuffer, {
    executionProviders: ['wasm'],
  })
  return { session: s, backend: 'wasm' }
}

async function handleInitModels(payload: InitModelsPayload) {
  const { baseUrl, yoloVariant } = payload
  lines = payload.lines
  wholeFrameFallback = payload.wholeFrameFallback
  yoloConfThreshold = payload.yoloConfThreshold
  confidenceThreshold = payload.confidenceThreshold
  bank = payload.bank

  ort.env.wasm.wasmPaths = new URL('./ort/', baseUrl).href
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 4)
    : 1
  ort.env.wasm.proxy = false

  let preferWebGpu = false
  if (typeof navigator !== 'undefined' && 'gpu' in navigator) {
    try {
      const adapter = await (navigator as Navigator & { gpu?: GPU }).gpu?.requestAdapter()
      preferWebGpu = Boolean(adapter)
    } catch {
      preferWebGpu = false
    }
  }

  const yoloFile = `${yoloVariant}.onnx`
  if (!yoloSession || loadedYoloVariant !== yoloVariant) {
    postMsg({
      type: 'MODEL_PROGRESS',
      payload: { model: yoloFile, loaded: 0, total: 1, stage: 'downloading' },
    })
    const { buffer } = await loadModelBuffer(yoloFile, baseUrl, (loaded, total) => {
      postMsg({
        type: 'MODEL_PROGRESS',
        payload: { model: yoloFile, loaded, total, stage: 'downloading' },
      })
    })
    postMsg({
      type: 'MODEL_PROGRESS',
      payload: { model: yoloFile, loaded: 1, total: 1, stage: 'initializing' },
    })
    const created = await createSessionWithFallback(buffer, preferWebGpu)
    yoloSession = created.session
    activeBackend = created.backend
    loadedYoloVariant = yoloVariant
  }

  if (!siglipSession) {
    const siglipFile = 'siglip2_vision.onnx'
    postMsg({
      type: 'MODEL_PROGRESS',
      payload: { model: siglipFile, loaded: 0, total: 1, stage: 'downloading' },
    })
    const { buffer } = await loadModelBuffer(siglipFile, baseUrl, (loaded, total) => {
      postMsg({
        type: 'MODEL_PROGRESS',
        payload: { model: siglipFile, loaded, total, stage: 'downloading' },
      })
    })
    postMsg({
      type: 'MODEL_PROGRESS',
      payload: { model: siglipFile, loaded: 1, total: 1, stage: 'initializing' },
    })
    const created = await createSessionWithFallback(buffer, activeBackend === 'webgpu')
    siglipSession = created.session
    if (created.backend === 'wasm') activeBackend = 'wasm'
  }

  postMsg({
    type: 'MODELS_READY',
    payload: {
      backend: activeBackend,
      yoloVariant: loadedYoloVariant,
    },
  })
}

function decodeYoloDetections(
  outputData: Float32Array,
  scale: number,
  padX: number,
  padY: number,
  origWidth: number,
  origHeight: number,
  confThresh: number,
): RawDetection[] {
  const dets: RawDetection[] = []
  const count = Math.floor(outputData.length / 6)
  for (let i = 0; i < count; i++) {
    const off = i * 6
    const score = outputData[off + 4]
    if (score < confThresh) continue
    const clsId = Math.round(outputData[off + 5])
    const yoloClass = COCO_TRAFFIC_ID_MAP[clsId]
    if (!yoloClass) continue

    const x1 = Math.max(0, Math.min(1, (outputData[off] - padX) / scale / origWidth))
    const y1 = Math.max(0, Math.min(1, (outputData[off + 1] - padY) / scale / origHeight))
    const x2 = Math.max(0, Math.min(1, (outputData[off + 2] - padX) / scale / origWidth))
    const y2 = Math.max(0, Math.min(1, (outputData[off + 3] - padY) / scale / origHeight))
    if (x2 - x1 < 0.008 || y2 - y1 < 0.008) continue

    dets.push({
      bbox: { x1, y1, x2, y2 },
      yoloClass,
      score,
    })
  }
  return dets
}

async function maybeCaptureBestCrop(
  track: ActiveTrack,
  bitmap: ImageBitmap,
  clipIndex: number,
  clipTimeSec: number,
) {
  const existing = trackCrops.get(track.trackId) || []
  const lastT = trackLastSampleTime.get(track.trackId) ?? -999
  if (existing.length >= 3 && clipTimeSec - lastT < 0.35) return

  const bw = track.bbox.x2 - track.bbox.x1
  const bh = track.bbox.y2 - track.bbox.y1
  const area = bw * bh
  if (area < 0.0005) return

  // Heuristic pre-filter before doing canvas work
  const approxQuality = area * track.yoloScore
  const minExisting = existing.length >= 3 ? existing[existing.length - 1].quality : 0
  if (existing.length >= 3 && approxQuality * 1.6 < minExisting) return

  const { tensorData, cropBlob, sharpnessScore } = await letterboxCropSiglip(bitmap, track.bbox, 224)
  const quality = area * track.yoloScore * (1 + Math.min(2, sharpnessScore / 20))

  // For pedestrians we only need 1 clean crop thumbnail (no tensorData needed)
  const candidate: TrackCandidateCrop = {
    quality,
    tensorData: track.yoloClass === 'person' ? new Float32Array(0) : tensorData,
    cropBlob,
    bbox: track.bbox,
    clipIndex,
    clipTimeSec,
  }

  const next = [...existing, candidate].sort((a, b) => b.quality - a.quality).slice(0, 3)
  trackCrops.set(track.trackId, next)
  trackLastSampleTime.set(track.trackId, clipTimeSec)
}

async function embedAndClassifyTrack(track: ActiveTrack): Promise<{
  classId: HkClassId
  confidence: number
  margin: number
  needsReview: boolean
  embedding?: number[]
  bestCrop?: TrackCandidateCrop
}> {
  const crops = trackCrops.get(track.trackId) || []
  const bestCrop = crops[0]

  if (track.yoloClass === 'person') {
    const res = classifyWithHybridEngine({
      yoloClass: 'person',
      yoloConfidence: track.yoloScore,
      bbox: track.bbox,
      bank,
      confidenceThreshold,
    })
    return { ...res, bestCrop }
  }

  if (!siglipSession || crops.length === 0) {
    const res = classifyWithHybridEngine({
      yoloClass: track.yoloClass,
      yoloConfidence: track.yoloScore,
      bbox: track.bbox,
      bank,
      confidenceThreshold,
    })
    return { ...res, bestCrop }
  }

  // Run SigLIP2 vision encoder on top 1..3 best crops and L2-average
  const frameEmbeddings: number[][] = []
  const inputName = siglipSession.inputNames[0] || 'pixel_values'
  for (const c of crops.slice(0, 3)) {
    if (c.tensorData.length === 0) continue
    const tensor = new ort.Tensor('float32', c.tensorData, [1, 3, 224, 224])
    const out = await siglipSession.run({ [inputName]: tensor })
    const pooler = out.pooler_output || out[siglipSession.outputNames[0]]
    if (pooler && pooler.data) {
      frameEmbeddings.push(l2Normalize(pooler.data as Float32Array))
    }
  }

  const avgEmb = frameEmbeddings.length > 0 ? averageEmbeddings(frameEmbeddings) : undefined
  const res = classifyWithHybridEngine({
    embedding: avgEmb,
    yoloClass: track.yoloClass,
    yoloConfidence: track.yoloScore,
    bbox: track.bbox,
    bank,
    confidenceThreshold,
  })

  return {
    ...res,
    embedding: avgEmb,
    bestCrop,
  }
}

async function handleProcessFrame(payload: ProcessFramePayload) {
  const { bitmap, clipIndex, clipTimeSec, stitchedTimeSec, realTimestampMs, frameIndex } = payload
  try {
    if (!yoloSession) {
      throw new Error('YOLO model not initialized')
    }

    const prep = letterboxYolo(bitmap, 640)
    const yoloInputName = yoloSession.inputNames[0] || 'images'
    const yoloTensor = new ort.Tensor('float32', prep.tensorData, [1, 3, 640, 640])
    const yoloOut = await yoloSession.run({ [yoloInputName]: yoloTensor })
    const outTensor = yoloOut.output0 || yoloOut[yoloSession.outputNames[0]]
    const detections = decodeYoloDetections(
      outTensor.data as Float32Array,
      prep.scale,
      prep.padX,
      prep.padY,
      prep.origWidth,
      prep.origHeight,
      Math.min(0.18, yoloConfThreshold),
    )

    const { activeTracks, removedTracks } = tracker.update(detections)

    // Clean up memory for expired tracks
    for (const dead of removedTracks) {
      trackCrops.delete(dead.trackId)
      trackFirstAnchor.delete(dead.trackId)
      trackKnownClass.delete(dead.trackId)
      trackLastSampleTime.delete(dead.trackId)
    }

    const enabledLines = lines.filter((l) => l.enabled)
    const newEvents: CountEvent[] = []
    const newCrops: LocalCropRecord[] = []

    for (const track of activeTracks) {
      if (!trackFirstAnchor.has(track.trackId)) {
        trackFirstAnchor.set(track.trackId, { ...track.currAnchor })
      }
      await maybeCaptureBestCrop(track, bitmap, clipIndex, clipTimeSec)

      // 1. Check virtual detection line crossings
      if (enabledLines.length > 0 && track.hits >= 2) {
        for (const line of enabledLines) {
          if (track.countedLines.has(line.id)) continue
          if (!lineMatchesYoloClass(line, track.yoloClass)) continue

          const dir = checkLineCrossing(track.prevAnchor, track.currAnchor, line)
          if (dir) {
            track.countedLines.add(line.id)
            const classified = await embedAndClassifyTrack(track)
            trackKnownClass.set(track.trackId, {
              classId: classified.classId,
              confidence: classified.confidence,
              needsReview: classified.needsReview,
            })

            const evId = `ev_${sessionId}_${Date.now()}_${eventSeq++}`
            const cropId = classified.bestCrop ? `crop_${evId}` : undefined
            const dirLabel = dir === 'AB' ? line.dirABLabel : line.dirBALabel

            newEvents.push({
              id: evId,
              sessionId,
              clipIndex,
              clipTimeSec,
              stitchedTimeSec,
              realTimestampMs,
              lineId: line.id,
              lineName: line.name,
              direction: dir,
              directionLabel: dirLabel,
              trackId: track.trackId,
              classId: classified.classId,
              yoloClass: track.yoloClass,
              yoloConfidence: Number(track.yoloScore.toFixed(3)),
              confidence: classified.confidence,
              margin: classified.margin,
              embedding: classified.embedding,
              needsReview: classified.needsReview,
              reviewed: false,
              deleted: false,
              source: 'ai',
              cropId,
              bbox: track.bbox,
              createdAt: Date.now(),
            })

            if (classified.bestCrop && cropId) {
              newCrops.push({
                id: cropId,
                sessionId,
                eventId: evId,
                clipIndex: classified.bestCrop.clipIndex,
                clipTimeSec: classified.bestCrop.clipTimeSec,
                blob: classified.bestCrop.cropBlob,
                frameBbox: classified.bestCrop.bbox,
                frameWidth: prep.origWidth,
                frameHeight: prep.origHeight,
                classId: classified.classId,
                createdAt: Date.now(),
              })
            }
          }
        }
      } else if (enabledLines.length === 0 && wholeFrameFallback && !track.countedWholeFrame) {
        // 2. Whole-frame unique object fallback when no lines are enabled
        const first = trackFirstAnchor.get(track.trackId) || track.currAnchor
        const moved = Math.hypot(track.currAnchor.x - first.x, track.currAnchor.y - first.y)
        if (track.hits >= 4 && (moved > 0.025 || track.hits >= 10)) {
          track.countedWholeFrame = true
          const classified = await embedAndClassifyTrack(track)
          trackKnownClass.set(track.trackId, {
            classId: classified.classId,
            confidence: classified.confidence,
            needsReview: classified.needsReview,
          })

          const evId = `ev_${sessionId}_${Date.now()}_${eventSeq++}`
          const cropId = classified.bestCrop ? `crop_${evId}` : undefined
          newEvents.push({
            id: evId,
            sessionId,
            clipIndex,
            clipTimeSec,
            stitchedTimeSec,
            realTimestampMs,
            lineId: 'whole_frame',
            lineName: '全畫面計數 (Whole Frame)',
            direction: 'WHOLE',
            directionLabel: '全畫面',
            trackId: track.trackId,
            classId: classified.classId,
            yoloClass: track.yoloClass,
            yoloConfidence: Number(track.yoloScore.toFixed(3)),
            confidence: classified.confidence,
            margin: classified.margin,
            embedding: classified.embedding,
            needsReview: classified.needsReview,
            reviewed: false,
            deleted: false,
            source: 'ai',
            cropId,
            bbox: track.bbox,
            createdAt: Date.now(),
          })

          if (classified.bestCrop && cropId) {
            newCrops.push({
              id: cropId,
              sessionId,
              eventId: evId,
              clipIndex: classified.bestCrop.clipIndex,
              clipTimeSec: classified.bestCrop.clipTimeSec,
              blob: classified.bestCrop.cropBlob,
              frameBbox: classified.bestCrop.bbox,
              frameWidth: prep.origWidth,
              frameHeight: prep.origHeight,
              classId: classified.classId,
              createdAt: Date.now(),
            })
          }
        }
      }
    }

    const overlayBoxes: TrackOverlayBox[] = activeTracks.map((t) => {
      const known = trackKnownClass.get(t.trackId)
      return {
        trackId: t.trackId,
        bbox: t.bbox,
        yoloClass: t.yoloClass,
        classId: known ? known.classId : defaultHkForCoarse(t.yoloClass),
        confidence: known ? known.confidence : t.yoloScore,
        needsReview: known ? known.needsReview : false,
        countedLines: Array.from(t.countedLines),
      }
    })

    postMsg({
      type: 'FRAME_RESULT',
      payload: {
        frameIndex,
        clipIndex,
        clipTimeSec,
        stitchedTimeSec,
        overlayBoxes,
        newEvents,
        newCrops,
      },
    })
  } finally {
    bitmap.close()
  }
}

self.onmessage = async (event: MessageEvent<WorkerInMessage>) => {
  const msg = event.data
  try {
    switch (msg.type) {
      case 'INIT_MODELS':
        await handleInitModels(msg.payload)
        break
      case 'START_SESSION':
        sessionId = msg.payload.sessionId
        lines = msg.payload.lines
        wholeFrameFallback = msg.payload.wholeFrameFallback
        yoloConfThreshold = msg.payload.yoloConfThreshold
        confidenceThreshold = msg.payload.confidenceThreshold
        bank = msg.payload.bank
        tracker.reset(msg.payload.startTrackId ?? 1)
        trackCrops.clear()
        trackFirstAnchor.clear()
        trackKnownClass.clear()
        trackLastSampleTime.clear()
        postMsg({ type: 'SESSION_STARTED' })
        break
      case 'UPDATE_CONFIG':
        if (msg.payload.lines) lines = msg.payload.lines
        if (msg.payload.wholeFrameFallback !== undefined) {
          wholeFrameFallback = msg.payload.wholeFrameFallback
        }
        if (msg.payload.yoloConfThreshold !== undefined) {
          yoloConfThreshold = msg.payload.yoloConfThreshold
        }
        if (msg.payload.confidenceThreshold !== undefined) {
          confidenceThreshold = msg.payload.confidenceThreshold
        }
        if (msg.payload.bank) bank = msg.payload.bank
        break
      case 'PROCESS_FRAME':
        await handleProcessFrame(msg.payload)
        break
      case 'FLUSH_TRACKS':
      case 'RESET':
        tracker.reset(1)
        trackCrops.clear()
        trackFirstAnchor.clear()
        trackKnownClass.clear()
        trackLastSampleTime.clear()
        postMsg({ type: 'FLUSHED' })
        break
    }
  } catch (err) {
    postMsg({
      type: 'ERROR',
      payload: {
        message: err instanceof Error ? err.message : String(err),
      },
    })
  }
}
