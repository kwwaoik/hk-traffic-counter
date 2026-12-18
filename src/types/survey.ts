import type { HkClassId, YoloCoarseClass } from './taxonomy'

export type LineFilter = 'all' | 'vehicles' | 'pedestrians'
export type CrossingDirection = 'AB' | 'BA' | 'WHOLE'
export type YoloModelVariant = 'yolov10n' | 'yolov10s'
export type InferenceBackend = 'webgpu' | 'wasm'
export type AppLang = 'zh-HK' | 'en'

export interface NormalizedPoint {
  x: number // 0..1
  y: number // 0..1
}

export interface DetectionLine {
  id: string
  name: string
  p1: NormalizedPoint
  p2: NormalizedPoint
  dirABLabel: string
  dirBALabel: string
  filter: LineFilter
  color: string
  enabled: boolean
}

export interface VideoClipMeta {
  id: string
  name: string
  sizeBytes: number
  durationSec: number
  width: number
  height: number
  /** Cumulative start offset in the stitched timeline (seconds) */
  offsetSec: number
  lastModified: number
}

export interface SessionCheckpoint {
  clipIndex: number
  videoTimeSec: number
  processedFrames: number
  savedAt: number
}

export interface SurveySession {
  id: string
  name: string
  location: string
  surveyor: string
  /** ISO string or local datetime ms for real-world start of clip 0 */
  startTimeMs: number
  clips: VideoClipMeta[]
  lines: DetectionLine[]
  wholeFrameFallback: boolean
  sampleFps: 3 | 5 | 8 | 12 | 15
  yoloVariant: YoloModelVariant
  confidenceThreshold: number
  yoloConfThreshold: number
  stabilizeCamera?: boolean
  hideLivePreview?: boolean
  coarseOnlyFastMode?: boolean
  pcuFactors: Record<HkClassId, number>
  status: 'draft' | 'running' | 'paused' | 'completed'
  checkpoint?: SessionCheckpoint
  isDemo?: boolean
  createdAt: number
  updatedAt: number
}

export interface BBoxNormalized {
  x1: number // 0..1
  y1: number // 0..1
  x2: number // 0..1
  y2: number // 0..1
}

export interface CountEvent {
  id: string
  sessionId: string
  clipIndex: number
  /** Time within that clip */
  clipTimeSec: number
  /** Cumulative stitched video time across all clips */
  stitchedTimeSec: number
  /** Real wall-clock timestamp in ms */
  realTimestampMs: number
  lineId: string
  lineName: string
  direction: CrossingDirection
  directionLabel: string
  trackId: number
  classId: HkClassId
  yoloClass: YoloCoarseClass
  yoloConfidence: number
  /** Classifier confidence 0..1 */
  confidence: number
  /** Margin between top-1 and top-2 class probabilities */
  margin: number
  /** 768-dim L2-normalized SigLIP embedding (stored as number[] for IDB portability) */
  embedding?: number[]
  needsReview: boolean
  /** True when the current AI classification was assisted by Fingerprint Bank exemplars */
  bankAssisted?: boolean
  reviewed: boolean
  deleted: boolean
  source: 'ai' | 'reviewed' | 'manual'
  cropId?: string
  bbox: BBoxNormalized
  createdAt: number
}

export interface LocalCropRecord {
  id: string
  sessionId: string
  eventId: string
  clipIndex: number
  clipTimeSec: number
  /** JPEG Blob stored strictly in local IndexedDB */
  blob: Blob
  /** Normalized bbox inside original frame for YOLO dataset export */
  frameBbox: BBoxNormalized
  frameWidth: number
  frameHeight: number
  classId: HkClassId
  createdAt: number
}

export interface TrackOverlayBox {
  trackId: number
  bbox: BBoxNormalized
  yoloClass: YoloCoarseClass
  classId: HkClassId
  confidence: number
  needsReview: boolean
  countedLines: string[]
}

export interface CameraOffsetSample {
  dx: number
  dy: number
  confidence: number
}

export interface TrajectoryFrameSample {
  id: string // `${sessionId}_${clipIndex}_${Math.round(clipTimeSec * 10)}`
  sessionId: string
  clipIndex: number
  clipTimeSec: number
  boxes: TrackOverlayBox[]
  cameraOffset?: CameraOffsetSample
}

export interface FingerprintExemplar {
  id: string
  classId: HkClassId
  embedding: number[]
  /** Optional YOLO coarse hint at confirmation time */
  yoloClass?: YoloCoarseClass
  sourceLabel?: string
  createdAt: number
}

export interface FingerprintBankFile {
  version: 1
  bankName: string
  updatedAt: string
  encoder: string
  embeddingDim: number
  exemplars: FingerprintExemplar[]
}

export interface CameraPreset {
  id: string
  name: string
  lines: DetectionLine[]
  wholeFrameFallback: boolean
  createdAt: number
}

export interface VisualCluster {
  id: string
  suggestedClass: HkClassId
  avgConfidence: number
  events: CountEvent[]
  medoidIds: string[]
}
