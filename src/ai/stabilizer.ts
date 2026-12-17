import type { BBoxNormalized } from '../types/survey'

export const STAB_W = 160
export const STAB_H = 90

export interface CameraOffset {
  dx: number // normalized -0.15..+0.15 (current frame shift relative to reference)
  dy: number // normalized -0.15..+0.15
  confidence: number // 0..1
  validPatches: number
}

const PATCH_W = 28
const PATCH_H = 18
const PATCH_COLS = [20, 50, 80, 110] as const
const PATCH_ROWS = [14, 34, 54] as const
const MAX_SHIFT_X = 18
const MAX_SHIFT_Y = 12

let stabCanvas: OffscreenCanvas | null = null
let stabCtx: OffscreenCanvasRenderingContext2D | null = null

export function computeEdgeMapFromRgba(
  rgba: Uint8ClampedArray,
  w = STAB_W,
  h = STAB_H,
): Uint8Array {
  const n = w * h
  const lum = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    const p = i * 4
    lum[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8
  }

  const edge = new Uint8Array(n)
  for (let y = 1; y < h - 1; y++) {
    const row = y * w
    const rowUp = row - w
    const rowDn = row + w
    for (let x = 1; x < w - 1; x++) {
      const gx =
        -lum[rowUp + x - 1] +
        lum[rowUp + x + 1] +
        2 * (-lum[row + x - 1] + lum[row + x + 1]) -
        lum[rowDn + x - 1] +
        lum[rowDn + x + 1]
      const gy =
        -lum[rowUp + x - 1] -
        2 * lum[rowUp + x] -
        lum[rowUp + x + 1] +
        lum[rowDn + x - 1] +
        2 * lum[rowDn + x] +
        lum[rowDn + x + 1]
      const mag = (Math.abs(gx) + Math.abs(gy)) >> 2
      edge[row + x] = mag > 255 ? 255 : mag
    }
  }
  return edge
}

export function extractEdgeMapFromBitmap(bitmap: ImageBitmap): Uint8Array {
  if (!stabCanvas) {
    stabCanvas = new OffscreenCanvas(STAB_W, STAB_H)
    stabCtx = stabCanvas.getContext('2d', { willReadFrequently: true })
  }
  if (!stabCtx) throw new Error('OffscreenCanvas 2D context unavailable for stabilizer')
  stabCtx.drawImage(bitmap, 0, 0, STAB_W, STAB_H)
  const data = stabCtx.getImageData(0, 0, STAB_W, STAB_H).data
  return computeEdgeMapFromRgba(data, STAB_W, STAB_H)
}

function overlapAreaRatio(
  ax1: number,
  ay1: number,
  ax2: number,
  ay2: number,
  bx1: number,
  by1: number,
  bx2: number,
  by2: number,
): number {
  const ix = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1))
  const iy = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1))
  const inter = ix * iy
  if (inter <= 0) return 0
  const area = Math.max(1e-6, (ax2 - ax1) * (ay2 - ay1))
  return inter / area
}

function patchSadSubsampled(
  ref: Uint8Array,
  cur: Uint8Array,
  rx: number,
  ry: number,
  sx: number,
  sy: number,
  step = 2,
): number {
  let sad = 0
  for (let py = 0; py < PATCH_H; py += step) {
    const refRow = (ry + py) * STAB_W + rx
    const curRow = (ry + sy + py) * STAB_W + (rx + sx)
    for (let px = 0; px < PATCH_W; px += step) {
      sad += Math.abs(ref[refRow + px] - cur[curRow + px])
    }
  }
  return sad
}

function patchMeanEdge(ref: Uint8Array, rx: number, ry: number): number {
  let sum = 0
  let cnt = 0
  for (let py = 0; py < PATCH_H; py += 2) {
    const row = (ry + py) * STAB_W + rx
    for (let px = 0; px < PATCH_W; px += 2) {
      sum += ref[row + px]
      cnt++
    }
  }
  return cnt > 0 ? sum / cnt : 0
}

function medianValue(arr: number[]): number {
  const sorted = [...arr].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5
}

export class CameraStabilizer {
  private refEdgeMap: Uint8Array | null = null
  private prevSx = 0
  private prevSy = 0

  reset(): void {
    this.refEdgeMap = null
    this.prevSx = 0
    this.prevSy = 0
  }

  hasReference(): boolean {
    return this.refEdgeMap !== null
  }

  estimateFromBitmap(bitmap: ImageBitmap, dynamicBoxes: BBoxNormalized[]): CameraOffset {
    const edge = extractEdgeMapFromBitmap(bitmap)
    return this.estimateFromEdgeMap(edge, dynamicBoxes)
  }

  estimateFromEdgeMap(edgeMap: Uint8Array, dynamicBoxes: BBoxNormalized[]): CameraOffset {
    if (!this.refEdgeMap) {
      this.refEdgeMap = edgeMap.slice()
      this.prevSx = 0
      this.prevSy = 0
      return { dx: 0, dy: 0, confidence: 1, validPatches: PATCH_COLS.length * PATCH_ROWS.length }
    }

    const ref = this.refEdgeMap
    const centerSx = Math.max(-MAX_SHIFT_X, Math.min(MAX_SHIFT_X, Math.round(this.prevSx)))
    const centerSy = Math.max(-MAX_SHIFT_Y, Math.min(MAX_SHIFT_Y, Math.round(this.prevSy)))

    const estXs: number[] = []
    const estYs: number[] = []

    for (const ry of PATCH_ROWS) {
      for (const rx of PATCH_COLS) {
        // Skip low-texture regions (e.g. uniform sky or empty tarmac)
        if (patchMeanEdge(ref, rx, ry) < 8) continue

        // Skip patches overlapped by moving vehicles/pedestrians
        const pNormX1 = (rx + this.prevSx) / STAB_W
        const pNormY1 = (ry + this.prevSy) / STAB_H
        const pNormX2 = (rx + this.prevSx + PATCH_W) / STAB_W
        const pNormY2 = (ry + this.prevSy + PATCH_H) / STAB_H
        let occluded = false
        for (const box of dynamicBoxes) {
          if (
            overlapAreaRatio(
              pNormX1,
              pNormY1,
              pNormX2,
              pNormY2,
              box.x1 - 0.04,
              box.y1 - 0.04,
              box.x2 + 0.04,
              box.y2 + 0.04,
            ) > 0.35
          ) {
            occluded = true
            break
          }
        }
        if (occluded) continue

        // Coarse search around previous shift
        let bestSx = centerSx
        let bestSy = centerSy
        let bestSad = Infinity
        const xMin = Math.max(-MAX_SHIFT_X, centerSx - 14)
        const xMax = Math.min(MAX_SHIFT_X, centerSx + 14)
        const yMin = Math.max(-MAX_SHIFT_Y, centerSy - 10)
        const yMax = Math.min(MAX_SHIFT_Y, centerSy + 10)

        for (let sy = yMin; sy <= yMax; sy += 2) {
          for (let sx = xMin; sx <= xMax; sx += 2) {
            const sad = patchSadSubsampled(ref, edgeMap, rx, ry, sx, sy, 2)
            if (sad < bestSad) {
              bestSad = sad
              bestSx = sx
              bestSy = sy
            }
          }
        }

        // Fine search +-2 px at step 1
        let fineSx = bestSx
        let fineSy = bestSy
        let fineBest = Infinity
        for (let sy = Math.max(-MAX_SHIFT_Y, bestSy - 2); sy <= Math.min(MAX_SHIFT_Y, bestSy + 2); sy++) {
          for (let sx = Math.max(-MAX_SHIFT_X, bestSx - 2); sx <= Math.min(MAX_SHIFT_X, bestSx + 2); sx++) {
            const sad = patchSadSubsampled(ref, edgeMap, rx, ry, sx, sy, 1)
            if (sad < fineBest) {
              fineBest = sad
              fineSx = sx
              fineSy = sy
            }
          }
        }

        // Sub-pixel 1D parabolic refinement
        let subSx = fineSx
        if (fineSx > -MAX_SHIFT_X && fineSx < MAX_SHIFT_X) {
          const left = patchSadSubsampled(ref, edgeMap, rx, ry, fineSx - 1, fineSy, 1)
          const right = patchSadSubsampled(ref, edgeMap, rx, ry, fineSx + 1, fineSy, 1)
          const denom = 2 * (left - 2 * fineBest + right)
          if (denom > 1e-3) {
            subSx += Math.max(-0.5, Math.min(0.5, (left - right) / denom))
          }
        }

        let subSy = fineSy
        if (fineSy > -MAX_SHIFT_Y && fineSy < MAX_SHIFT_Y) {
          const up = patchSadSubsampled(ref, edgeMap, rx, ry, fineSx, fineSy - 1, 1)
          const down = patchSadSubsampled(ref, edgeMap, rx, ry, fineSx, fineSy + 1, 1)
          const denom = 2 * (up - 2 * fineBest + down)
          if (denom > 1e-3) {
            subSy += Math.max(-0.5, Math.min(0.5, (up - down) / denom))
          }
        }

        estXs.push(subSx)
        estYs.push(subSy)
      }
    }

    if (estXs.length < 3) {
      // Heavy occlusion fallback: gently hold last offset with low confidence
      return {
        dx: Number((this.prevSx / STAB_W).toFixed(5)),
        dy: Number((this.prevSy / STAB_H).toFixed(5)),
        confidence: 0.25,
        validPatches: estXs.length,
      }
    }

    const medX = medianValue(estXs)
    const medY = medianValue(estYs)
    let sumX = 0
    let sumY = 0
    let inliers = 0
    for (let i = 0; i < estXs.length; i++) {
      if (Math.hypot(estXs[i] - medX, estYs[i] - medY) <= 2.5) {
        sumX += estXs[i]
        sumY += estYs[i]
        inliers++
      }
    }

    const finalSx = inliers > 0 ? sumX / inliers : medX
    const finalSy = inliers > 0 ? sumY / inliers : medY
    this.prevSx = finalSx
    this.prevSy = finalSy

    const conf = Math.min(1, inliers / 6)
    return {
      dx: Number(Math.max(-0.15, Math.min(0.15, finalSx / STAB_W)).toFixed(5)),
      dy: Number(Math.max(-0.15, Math.min(0.15, finalSy / STAB_H)).toFixed(5)),
      confidence: Number(conf.toFixed(3)),
      validPatches: inliers,
    }
  }
}
