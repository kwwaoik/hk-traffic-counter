/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web'
import { loadModelBuffer } from '../storage/modelLoader'
import type {
  BBoxNormalized,
  CameraOffsetSample,
  CountEvent,
  DetectionLine,
  FingerprintExemplar,
  InferenceBackend,
  LocalCropRecord,
  TrackOverlayBox,
  YoloModelVariant,
} from '../types/survey'
import { COCO_TRAFFIC_ID_MAP, type HkClassId, type YoloCoarseClass } from '../types/taxonomy'
import {
  ByteTracker,
  applyClassAgnosticNms,
  iou,
  type ActiveTrack,
  type RawDetection,
} from './bytetrack'
import { classifyWithHybridEngine, l2Normalize } from './classifier'
import { checkLineCrossing, lineMatchesYoloClass } from './geometry'
import { extractCropThumbnailOnly, letterboxCropSiglip, letterboxYolo } from './preprocess'
import { CameraStabilizer } from './stabilizer'

interface InitModelsPayload {
  baseUrl: string
  yoloVariant: YoloModelVariant
  yoloConfThreshold: number
  confidenceThreshold: number
  stabilizeCamera: boolean
  coarseOnlyFastMode: boolean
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
  stabilizeCamera: boolean
  coarseOnlyFastMode: boolean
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

let yoloSession: ort.InferenceSession | null = null
let siglipSession: ort.InferenceSession | null = null
let loadedYoloVariant: YoloModelVariant | null = null
let activeBackend: InferenceBackend = 'wasm'
let activeWasmThreads = 1

let sessionId = 'session'
let lines: DetectionLine[] = []
let wholeFrameFallback = false
let yoloConfThreshold = 0.28
let confidenceThreshold = 0.62
let stabilizeCamera = true
let coarseOnlyFastMode = false
let bank: FingerprintExemplar[] = []

const tracker = new ByteTracker({ highThresh: 0.28, lowThresh: 0.15, maxLostFrames: 8 })
const stabilizer = new CameraStabilizer()
const trackFirstAnchor = new Map<number, { x: number; y: number }>()
const trackKnownClass = new Map<
  number,
  { classId: HkClassId; confidence: number; needsReview: boolean }
>()
let lastClipIndex = -1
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

function clampBox(b: BBoxNormalized): BBoxNormalized {
  const x1 = Math.max(0, Math.min(0.99, b.x1))
  const y1 = Math.max(0, Math.min(0.99, b.y1))
  const x2 = Math.max(x1 + 0.005, Math.min(1, b.x2))
  const y2 = Math.max(y1 + 0.005, Math.min(1, b.y2))
  return { x1, y1, x2, y2 }
}

async function createSessionWithFallback(
  modelBuffer: ArrayBuffer,
  preferWebGpu: boolean,
): Promise<{ session: ort.InferenceSession; backend: InferenceBackend; threads: number }> {
  if (preferWebGpu) {
    try {
      const s = await ort.InferenceSession.create(modelBuffer, {
        executionProviders: ['webgpu'],
      })
      return { session: s, backend: 'webgpu', threads: 1 }
    } catch (err) {
      console.warn('[aiWorker] WebGPU session creation failed, falling back to WASM:', err)
    }
  }

  try {
    const s = await ort.InferenceSession.create(modelBuffer, {
      executionProviders: ['wasm'],
    })
    return { session: s, backend: 'wasm', threads: ort.env.wasm.numThreads ?? 1 }
  } catch (err) {
    if ((ort.env.wasm.numThreads ?? 1) > 1) {
      console.warn('[aiWorker] Multi-thread WASM failed, retrying single-thread:', err)
      ort.env.wasm.numThreads = 1
      const s = await ort.InferenceSession.create(modelBuffer, {
        executionProviders: ['wasm'],
      })
      return { session: s, backend: 'wasm', threads: 1 }
    }
    throw err
  }
}

async function handleInitModels(payload: InitModelsPayload) {
  const { baseUrl, yoloVariant } = payload
  lines = payload.lines
  wholeFrameFallback = payload.wholeFrameFallback
  yoloConfThreshold = payload.yoloConfThreshold
  confidenceThreshold = payload.confidenceThreshold
  stabilizeCamera = payload.stabilizeCamera
  coarseOnlyFastMode = payload.coarseOnlyFastMode
  bank = payload.bank

  ort.env.wasm.wasmPaths = new URL('./ort/', baseUrl).href
  const hwCores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4
  const targetThreads = self.crossOriginIsolated ? Math.min(6, Math.max(2, hwCores - 1)) : 1
  ort.env.wasm.numThreads = targetThreads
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
    activeWasmThreads = created.threads
    loadedYoloVariant = yoloVariant
  }

  if (!coarseOnlyFastMode && !siglipSession) {
    const siglipFile = 'siglip2_p32_vision.onnx'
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
    // Keep dynamically quantized INT8 SigLIP2 on multi-thread WASM: ORT Web's WebGPU EP
    // lacks native INT8 matmul kernels and can silently collapse vision embeddings on some GPUs.
    const created = await createSessionWithFallback(buffer, false)
    siglipSession = created.session
    activeWasmThreads = created.threads
  }

  postMsg({
    type: 'MODELS_READY',
    payload: {
      backend: activeBackend,
      wasmThreads: activeBackend === 'webgpu' ? 1 : activeWasmThreads,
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
  return applyClassAgnosticNms(dets)
}

async function classifyCrossingOnce(
  track: ActiveTrack,
  bitmap: ImageBitmap,
  rawBbox: BBoxNormalized,
): Promise<{
  classId: HkClassId
  confidence: number
  margin: number
  needsReview: boolean
  bankAssisted: boolean
  embedding?: number[]
  cropBlob?: Blob
}> {
  if (track.yoloClass === 'person' || coarseOnlyFastMode || !siglipSession) {
    const cropBlob = await extractCropThumbnailOnly(bitmap, rawBbox)
    const res = classifyWithHybridEngine({
      yoloClass: track.yoloClass,
      yoloConfidence: track.yoloScore,
      bbox: rawBbox,
      bank,
      confidenceThreshold,
    })
    return {
      ...res,
      needsReview: track.yoloClass === 'person' ? res.needsReview : !coarseOnlyFastMode,
      cropBlob,
    }
  }

  const { tensorData, cropBlob } = await letterboxCropSiglip(bitmap, rawBbox, 256)
  const inputName = siglipSession.inputNames[0] || 'pixel_values'
  const tensor = new ort.Tensor('float32', tensorData, [1, 3, 256, 256])
  const out = await siglipSession.run({ [inputName]: tensor })
  const pooler = out.pooler_output || out[siglipSession.outputNames[0]]
  const embedding = pooler?.data ? l2Normalize(pooler.data as Float32Array) : undefined

  const res = classifyWithHybridEngine({
    embedding,
    yoloClass: track.yoloClass,
    yoloConfidence: track.yoloScore,
    bbox: rawBbox,
    bank,
    confidenceThreshold,
  })

  return {
    ...res,
    embedding,
    cropBlob,
  }
}

async function handleProcessFrame(payload: ProcessFramePayload) {
  const { bitmap, clipIndex, clipTimeSec, stitchedTimeSec, realTimestampMs, frameIndex } = payload
  try {
    if (!yoloSession) {
      throw new Error('YOLO model not initialized')
    }

    if (clipIndex !== lastClipIndex) {
      stabilizer.reset()
      lastClipIndex = clipIndex
    }

    const prep = letterboxYolo(bitmap, 640)
    const yoloInputName = yoloSession.inputNames[0] || 'images'
    const yoloTensor = new ort.Tensor('float32', prep.tensorData, [1, 3, 640, 640])
    const yoloOut = await yoloSession.run({ [yoloInputName]: yoloTensor })
    const outTensor = yoloOut.output0 || yoloOut[yoloSession.outputNames[0]]
    const rawDetections = decodeYoloDetections(
      outTensor.data as Float32Array,
      prep.scale,
      prep.padX,
      prep.padY,
      prep.origWidth,
      prep.origHeight,
      Math.min(0.15, yoloConfThreshold),
    )

    // Estimate background camera shake (dx, dy) masking out moving YOLO boxes
    const offset: CameraOffsetSample = stabilizeCamera
      ? stabilizer.estimateFromBitmap(
          bitmap,
          rawDetections.map((d) => d.bbox),
        )
      : { dx: 0, dy: 0, confidence: 1 }

    // Shift detections into stabilized reference coordinate system before tracking & crossing
    const stabilizedDetections: RawDetection[] =
      stabilizeCamera && (offset.dx !== 0 || offset.dy !== 0)
        ? rawDetections.map((d) => ({
            ...d,
            bbox: {
              x1: d.bbox.x1 - offset.dx,
              y1: d.bbox.y1 - offset.dy,
              x2: d.bbox.x2 - offset.dx,
              y2: d.bbox.y2 - offset.dy,
            },
          }))
        : rawDetections

    const { activeTracks, removedTracks } = tracker.update(stabilizedDetections)

    for (const dead of removedTracks) {
      trackFirstAnchor.delete(dead.trackId)
      trackKnownClass.delete(dead.trackId)
    }

    const enabledLines = lines.filter((l) => l.enabled)
    const newEvents: CountEvent[] = []
    const newCrops: LocalCropRecord[] = []

    for (const track of activeTracks) {
      if (!trackFirstAnchor.has(track.trackId)) {
        trackFirstAnchor.set(track.trackId, { ...track.currAnchor })
      }

      // Raw frame bbox for cropping directly from current ImageBitmap
      const rawBbox = clampBox({
        x1: track.bbox.x1 + offset.dx,
        y1: track.bbox.y1 + offset.dy,
        x2: track.bbox.x2 + offset.dx,
        y2: track.bbox.y2 + offset.dy,
      })

      if (enabledLines.length > 0 && track.hits >= 2) {
        for (const line of enabledLines) {
          if (track.countedLines.has(line.id)) continue
          if (!lineMatchesYoloClass(line, track.yoloClass)) continue

          const dir = checkLineCrossing(track.prevAnchor, track.currAnchor, line)
          if (dir) {
            const alreadyCountedOverlap = activeTracks.some(
              (other) =>
                other.trackId !== track.trackId &&
                other.countedLines.has(line.id) &&
                iou(other.bbox, track.bbox) >= 0.45,
            )
            if (alreadyCountedOverlap) {
              track.countedLines.add(line.id)
              continue
            }
            track.countedLines.add(line.id)
            const classified = await classifyCrossingOnce(track, bitmap, rawBbox)
            trackKnownClass.set(track.trackId, {
              classId: classified.classId,
              confidence: classified.confidence,
              needsReview: classified.needsReview,
            })

            const evId = `ev_${sessionId}_${Date.now()}_${eventSeq++}`
            const cropId = classified.cropBlob ? `crop_${evId}` : undefined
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
              bankAssisted: classified.bankAssisted,
              reviewed: false,
              deleted: false,
              source: 'ai',
              cropId,
              bbox: rawBbox,
              createdAt: Date.now(),
            })

            if (classified.cropBlob && cropId) {
              newCrops.push({
                id: cropId,
                sessionId,
                eventId: evId,
                clipIndex,
                clipTimeSec,
                blob: classified.cropBlob,
                frameBbox: rawBbox,
                frameWidth: prep.origWidth,
                frameHeight: prep.origHeight,
                classId: classified.classId,
                createdAt: Date.now(),
              })
            }
          }
        }
      } else if (enabledLines.length === 0 && wholeFrameFallback && !track.countedWholeFrame) {
        const first = trackFirstAnchor.get(track.trackId) || track.currAnchor
        const moved = Math.hypot(track.currAnchor.x - first.x, track.currAnchor.y - first.y)
        if (track.hits >= 4 && (moved > 0.025 || track.hits >= 10)) {
          track.countedWholeFrame = true
          const classified = await classifyCrossingOnce(track, bitmap, rawBbox)
          trackKnownClass.set(track.trackId, {
            classId: classified.classId,
            confidence: classified.confidence,
            needsReview: classified.needsReview,
          })

          const evId = `ev_${sessionId}_${Date.now()}_${eventSeq++}`
          const cropId = classified.cropBlob ? `crop_${evId}` : undefined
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
            bankAssisted: classified.bankAssisted,
            reviewed: false,
            deleted: false,
            source: 'ai',
            cropId,
            bbox: rawBbox,
            createdAt: Date.now(),
          })

          if (classified.cropBlob && cropId) {
            newCrops.push({
              id: cropId,
              sessionId,
              eventId: evId,
              clipIndex,
              clipTimeSec,
              blob: classified.cropBlob,
              frameBbox: rawBbox,
              frameWidth: prep.origWidth,
              frameHeight: prep.origHeight,
              classId: classified.classId,
              createdAt: Date.now(),
            })
          }
        }
      }
    }

    // Overlay boxes in current raw frame coordinates so visual overlays align tightly on vehicles
    const overlayBoxes: TrackOverlayBox[] = activeTracks.map((t) => {
      const known = trackKnownClass.get(t.trackId)
      return {
        trackId: t.trackId,
        bbox: clampBox({
          x1: t.bbox.x1 + offset.dx,
          y1: t.bbox.y1 + offset.dy,
          x2: t.bbox.x2 + offset.dx,
          y2: t.bbox.y2 + offset.dy,
        }),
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
        cameraOffset: offset,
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
        stabilizeCamera = msg.payload.stabilizeCamera
        coarseOnlyFastMode = msg.payload.coarseOnlyFastMode
        bank = msg.payload.bank
        tracker.reset(msg.payload.startTrackId ?? 1)
        stabilizer.reset()
        lastClipIndex = -1
        trackFirstAnchor.clear()
        trackKnownClass.clear()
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
        if (msg.payload.stabilizeCamera !== undefined) {
          stabilizeCamera = msg.payload.stabilizeCamera
        }
        if (msg.payload.coarseOnlyFastMode !== undefined) {
          coarseOnlyFastMode = msg.payload.coarseOnlyFastMode
        }
        if (msg.payload.bank) bank = msg.payload.bank
        break
      case 'PROCESS_FRAME':
        await handleProcessFrame(msg.payload)
        break
      case 'FLUSH_TRACKS':
      case 'RESET':
        tracker.reset(1)
        stabilizer.reset()
        lastClipIndex = -1
        trackFirstAnchor.clear()
        trackKnownClass.clear()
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
