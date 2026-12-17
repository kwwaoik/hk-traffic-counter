import type { CrossingDirection, DetectionLine, NormalizedPoint } from '../types/survey'
import type { YoloCoarseClass } from '../types/taxonomy'

function cross(ax: number, ay: number, bx: number, by: number): number {
  return ax * by - ay * bx
}

function segmentsIntersect(
  p1: NormalizedPoint,
  p2: NormalizedPoint,
  q1: NormalizedPoint,
  q2: NormalizedPoint,
): boolean {
  const rX = p2.x - p1.x
  const rY = p2.y - p1.y
  const sX = q2.x - q1.x
  const sY = q2.y - q1.y

  const denom = cross(rX, rY, sX, sY)
  const qpx = q1.x - p1.x
  const qpy = q1.y - p1.y

  if (Math.abs(denom) < 1e-9) {
    // Collinear or parallel
    return false
  }

  const t = cross(qpx, qpy, sX, sY) / denom
  const u = cross(qpx, qpy, rX, rY) / denom
  return t >= 0 && t <= 1 && u >= 0 && u <= 1
}

/**
 * Determine if movement from prev -> curr crosses line (p1 -> p2).
 * Uses 2D cross product of line vector (p1->p2) with (p1->curr) to determine AB vs BA side.
 */
export function checkLineCrossing(
  prev: NormalizedPoint,
  curr: NormalizedPoint,
  line: DetectionLine,
): CrossingDirection | null {
  if (!line.enabled) return null
  const dx = curr.x - prev.x
  const dy = curr.y - prev.y
  if (Math.hypot(dx, dy) < 1e-4) return null

  if (!segmentsIntersect(prev, curr, line.p1, line.p2)) {
    return null
  }

  const lineVecX = line.p2.x - line.p1.x
  const lineVecY = line.p2.y - line.p1.y
  const prevSide = cross(lineVecX, lineVecY, prev.x - line.p1.x, prev.y - line.p1.y)
  const currSide = cross(lineVecX, lineVecY, curr.x - line.p1.x, curr.y - line.p1.y)

  if (prevSide <= 0 && currSide > 0) return 'AB'
  if (prevSide >= 0 && currSide < 0) return 'BA'
  // Fallback via motion dot product with line normal
  const normalX = -lineVecY
  const normalY = lineVecX
  return dx * normalX + dy * normalY >= 0 ? 'AB' : 'BA'
}

export function lineMatchesYoloClass(line: DetectionLine, yoloClass: YoloCoarseClass): boolean {
  if (line.filter === 'all') return true
  if (line.filter === 'pedestrians') return yoloClass === 'person'
  return yoloClass !== 'person'
}
