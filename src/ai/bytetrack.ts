import type { BBoxNormalized } from '../types/survey'
import type { YoloCoarseClass } from '../types/taxonomy'

export interface RawDetection {
  bbox: BBoxNormalized
  yoloClass: YoloCoarseClass
  score: number
}

export interface TrackBestFrame {
  quality: number
  embedding?: Float32Array
  cropBlob?: Blob
  bbox: BBoxNormalized
  clipIndex: number
  clipTimeSec: number
}

export interface ActiveTrack {
  trackId: number
  bbox: BBoxNormalized
  prevAnchor: { x: number; y: number }
  currAnchor: { x: number; y: number }
  vx: number
  vy: number
  yoloClass: YoloCoarseClass
  yoloScore: number
  hits: number
  lostFrames: number
  countedLines: Set<string>
  countedWholeFrame: boolean
  bestFrames: TrackBestFrame[]
}

export function iou(a: BBoxNormalized, b: BBoxNormalized): number {
  const ix1 = Math.max(a.x1, b.x1)
  const iy1 = Math.max(a.y1, b.y1)
  const ix2 = Math.min(a.x2, b.x2)
  const iy2 = Math.min(a.y2, b.y2)
  const iw = Math.max(0, ix2 - ix1)
  const ih = Math.max(0, iy2 - iy1)
  const inter = iw * ih
  if (inter <= 0) return 0
  const areaA = Math.max(1e-6, (a.x2 - a.x1) * (a.y2 - a.y1))
  const areaB = Math.max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1))
  return inter / (areaA + areaB - inter)
}

function coarseGroup(c: YoloCoarseClass): 'person' | 'twoWheel' | 'vehicle' {
  if (c === 'person') return 'person'
  if (c === 'bicycle' || c === 'motorcycle') return 'twoWheel'
  return 'vehicle'
}

function containmentRatio(a: BBoxNormalized, b: BBoxNormalized): number {
  const ix1 = Math.max(a.x1, b.x1)
  const iy1 = Math.max(a.y1, b.y1)
  const ix2 = Math.min(a.x2, b.x2)
  const iy2 = Math.min(a.y2, b.y2)
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1)
  if (inter <= 0) return 0
  const areaA = Math.max(1e-6, (a.x2 - a.x1) * (a.y2 - a.y1))
  const areaB = Math.max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1))
  return inter / Math.min(areaA, areaB)
}

export function applyClassAgnosticNms(
  detections: RawDetection[],
  iouThresh = 0.45,
  vehicleContainmentThresh = 0.78,
): RawDetection[] {
  const sorted = [...detections].sort((a, b) => b.score - a.score)
  const kept: RawDetection[] = []
  for (const d of sorted) {
    const g = coarseGroup(d.yoloClass)
    let dup = false
    for (const k of kept) {
      if (coarseGroup(k.yoloClass) !== g) continue
      if (iou(k.bbox, d.bbox) >= iouThresh) {
        dup = true
        break
      }
      if (g === 'vehicle' && containmentRatio(k.bbox, d.bbox) >= vehicleContainmentThresh) {
        dup = true
        break
      }
    }
    if (!dup) kept.push(d)
  }
  return kept
}

function predictBBox(t: ActiveTrack): BBoxNormalized {
  const stepScale = Math.min(2.0, 1 + t.lostFrames * 0.3)
  const dx = t.vx * stepScale
  const dy = t.vy * stepScale
  return {
    x1: Math.max(0, Math.min(1, t.bbox.x1 + dx)),
    y1: Math.max(0, Math.min(1, t.bbox.y1 + dy)),
    x2: Math.max(0, Math.min(1, t.bbox.x2 + dx)),
    y2: Math.max(0, Math.min(1, t.bbox.y2 + dy)),
  }
}

function classesCompatible(a: YoloCoarseClass, b: YoloCoarseClass): boolean {
  if (a === b) return true
  const veh = new Set<YoloCoarseClass>(['car', 'bus', 'truck'])
  if (veh.has(a) && veh.has(b)) return true
  const twoWheel = new Set<YoloCoarseClass>(['bicycle', 'motorcycle'])
  if (twoWheel.has(a) && twoWheel.has(b)) return true
  return false
}

function matchGreedy(
  tracks: ActiveTrack[],
  dets: RawDetection[],
  minIou: number,
): { matched: Array<[number, number]>; unmatchedTracks: number[]; unmatchedDets: number[] } {
  const pairs: Array<{ ti: number; di: number; score: number }> = []
  for (let ti = 0; ti < tracks.length; ti++) {
    const tr = tracks[ti]
    const pred = predictBBox(tr)
    const predW = Math.max(0.01, pred.x2 - pred.x1)
    const predH = Math.max(0.01, pred.y2 - pred.y1)
    const predCx = (pred.x1 + pred.x2) * 0.5
    const predCy = (pred.y1 + pred.y2) * 0.5
    const predArea = predW * predH
    const trackCx = (tr.bbox.x1 + tr.bbox.x2) * 0.5
    const trackCy = (tr.bbox.y1 + tr.bbox.y2) * 0.5
    const spd = Math.hypot(tr.vx, tr.vy)

    for (let di = 0; di < dets.length; di++) {
      if (!classesCompatible(tr.yoloClass, dets[di].yoloClass)) continue
      const detBox = dets[di].bbox
      const scoreIou = iou(pred, detBox)
      if (scoreIou >= minIou) {
        pairs.push({ ti, di, score: 1 + scoreIou })
        continue
      }

      // Perspective-scaled distance + size & directional consistency fallback
      const detW = Math.max(0.01, detBox.x2 - detBox.x1)
      const detH = Math.max(0.01, detBox.y2 - detBox.y1)
      const detCx = (detBox.x1 + detBox.x2) * 0.5
      const detCy = (detBox.y1 + detBox.y2) * 0.5
      const detArea = detW * detH
      const sizeRatio = Math.min(predArea / detArea, detArea / predArea)
      if (sizeRatio < 0.42) continue

      const dist = Math.hypot(detCx - predCx, detCy - predCy)
      const maxJump = Math.min(
        0.12,
        Math.max(0.025, 1.2 * Math.max(predW, predH)) * (1 + Math.min(2, tr.lostFrames) * 0.15),
      )
      if (dist > maxJump) continue

      if (tr.hits >= 3 && spd > 0.006) {
        const mvx = detCx - trackCx
        const mvy = detCy - trackCy
        const mvLen = Math.hypot(mvx, mvy)
        if (mvLen > 0.01) {
          const cosAng = (tr.vx * mvx + tr.vy * mvy) / (spd * mvLen)
          if (cosAng < 0.2) continue
        }
      }

      pairs.push({ ti, di, score: (1 - dist / maxJump) * 0.9 })
    }
  }
  pairs.sort((a, b) => b.score - a.score)

  const usedT = new Set<number>()
  const usedD = new Set<number>()
  const matched: Array<[number, number]> = []

  for (const p of pairs) {
    if (usedT.has(p.ti) || usedD.has(p.di)) continue
    usedT.add(p.ti)
    usedD.add(p.di)
    matched.push([p.ti, p.di])
  }

  const unmatchedTracks: number[] = []
  for (let ti = 0; ti < tracks.length; ti++) {
    if (!usedT.has(ti)) unmatchedTracks.push(ti)
  }
  const unmatchedDets: number[] = []
  for (let di = 0; di < dets.length; di++) {
    if (!usedD.has(di)) unmatchedDets.push(di)
  }
  return { matched, unmatchedTracks, unmatchedDets }
}

export function anchorOf(bbox: BBoxNormalized): { x: number; y: number } {
  return {
    x: (bbox.x1 + bbox.x2) * 0.5,
    y: bbox.y2,
  }
}

export class ByteTracker {
  private nextId = 1
  private tracks: ActiveTrack[] = []
  private readonly highThresh: number
  private readonly lowThresh: number
  private readonly maxLostFrames: number

  constructor(options?: { highThresh?: number; lowThresh?: number; maxLostFrames?: number }) {
    this.highThresh = options?.highThresh ?? 0.28
    this.lowThresh = options?.lowThresh ?? 0.15
    this.maxLostFrames = options?.maxLostFrames ?? 8
  }

  reset(startTrackId = 1): void {
    this.nextId = startTrackId
    this.tracks = []
  }

  getActiveTracks(): ActiveTrack[] {
    return this.tracks.filter((t) => t.lostFrames === 0)
  }

  getAllTracks(): ActiveTrack[] {
    return this.tracks
  }

  update(detections: RawDetection[]): {
    activeTracks: ActiveTrack[]
    removedTracks: ActiveTrack[]
  } {
    const highDets = detections.filter((d) => d.score >= this.highThresh)
    const lowDets = detections.filter((d) => d.score >= this.lowThresh && d.score < this.highThresh)

    // Stage 1: match existing tracks with high-confidence detections
    const stage1 = matchGreedy(this.tracks, highDets, 0.22)
    for (const [ti, di] of stage1.matched) {
      this.applyDetection(this.tracks[ti], highDets[di])
    }

    // Stage 2: match remaining active/lost tracks with low-confidence detections
    const remTracks = stage1.unmatchedTracks.map((idx) => this.tracks[idx])
    const stage2 = matchGreedy(remTracks, lowDets, 0.32)
    const matchedInStage2 = new Set<number>()
    for (const [rti, di] of stage2.matched) {
      const origIdx = stage1.unmatchedTracks[rti]
      matchedInStage2.add(origIdx)
      this.applyDetection(this.tracks[origIdx], lowDets[di])
    }

    // Increment lostFrames for unmatched tracks
    for (const idx of stage1.unmatchedTracks) {
      if (!matchedInStage2.has(idx)) {
        this.tracks[idx].lostFrames += 1
      }
    }

    // Spawn new tracks from unmatched high-confidence detections
    for (const di of stage1.unmatchedDets) {
      const det = highDets[di]
      const anchor = anchorOf(det.bbox)
      this.tracks.push({
        trackId: this.nextId++,
        bbox: det.bbox,
        prevAnchor: anchor,
        currAnchor: anchor,
        vx: 0,
        vy: 0,
        yoloClass: det.yoloClass,
        yoloScore: det.score,
        hits: 1,
        lostFrames: 0,
        countedLines: new Set(),
        countedWholeFrame: false,
        bestFrames: [],
      })
    }

    const kept: ActiveTrack[] = []
    const removedTracks: ActiveTrack[] = []
    for (const t of this.tracks) {
      const nearEdge =
        t.bbox.x1 < 0.03 || t.bbox.x2 > 0.97 || t.bbox.y1 < 0.04 || t.bbox.y2 > 0.96
      const bw = t.bbox.x2 - t.bbox.x1
      const bh = t.bbox.y2 - t.bbox.y1
      const vanishedFar = t.countedLines.size > 0 && t.lostFrames >= 2 && bw < 0.038 && bh < 0.075
      if (t.lostFrames <= this.maxLostFrames && !(nearEdge && t.lostFrames >= 3) && !vanishedFar) {
        kept.push(t)
      } else {
        removedTracks.push(t)
      }
    }
    this.tracks = kept

    return {
      activeTracks: this.tracks.filter((t) => t.lostFrames === 0),
      removedTracks,
    }
  }

  private applyDetection(track: ActiveTrack, det: RawDetection): void {
    const newAnchor = anchorOf(det.bbox)
    const alpha = 0.45
    const rawVx = newAnchor.x - track.currAnchor.x
    const rawVy = newAnchor.y - track.currAnchor.y
    track.vx = track.hits <= 1 ? rawVx : track.vx * (1 - alpha) + rawVx * alpha
    track.vy = track.hits <= 1 ? rawVy : track.vy * (1 - alpha) + rawVy * alpha
    track.prevAnchor = track.currAnchor
    track.currAnchor = newAnchor
    track.bbox = det.bbox
    if (det.score >= track.yoloScore * 0.9) {
      track.yoloClass = det.yoloClass
      track.yoloScore = det.score
    }
    track.hits += 1
    track.lostFrames = 0
  }
}
