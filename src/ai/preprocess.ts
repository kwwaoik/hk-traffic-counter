import type { BBoxNormalized } from '../types/survey'

export interface YoloPreprocessResult {
  tensorData: Float32Array
  scale: number
  padX: number
  padY: number
  origWidth: number
  origHeight: number
}

export interface SiglipCropResult {
  tensorData: Float32Array
  cropBlob: Blob
  sharpnessScore: number
}

let yoloCanvas: OffscreenCanvas | null = null
let yoloCtx: OffscreenCanvasRenderingContext2D | null = null
let siglipCanvas: OffscreenCanvas | null = null
let siglipCtx: OffscreenCanvasRenderingContext2D | null = null
let thumbCanvas: OffscreenCanvas | null = null
let thumbCtx: OffscreenCanvasRenderingContext2D | null = null

function getYoloCanvas(size: number): {
  canvas: OffscreenCanvas
  ctx: OffscreenCanvasRenderingContext2D
} {
  if (!yoloCanvas || yoloCanvas.width !== size) {
    yoloCanvas = new OffscreenCanvas(size, size)
    yoloCtx = yoloCanvas.getContext('2d', { willReadFrequently: true })
  }
  if (!yoloCtx) throw new Error('OffscreenCanvas 2D context unavailable for YOLO preprocessing')
  return { canvas: yoloCanvas, ctx: yoloCtx }
}

function getSiglipCanvas(size: number): {
  canvas: OffscreenCanvas
  ctx: OffscreenCanvasRenderingContext2D
} {
  if (!siglipCanvas || siglipCanvas.width !== size) {
    siglipCanvas = new OffscreenCanvas(size, size)
    siglipCtx = siglipCanvas.getContext('2d', { willReadFrequently: true })
  }
  if (!siglipCtx) throw new Error('OffscreenCanvas 2D context unavailable for SigLIP preprocessing')
  return { canvas: siglipCanvas, ctx: siglipCtx }
}

export function letterboxYolo(bitmap: ImageBitmap, size = 640): YoloPreprocessResult {
  const { ctx } = getYoloCanvas(size)
  const origWidth = bitmap.width
  const origHeight = bitmap.height
  const scale = Math.min(size / origWidth, size / origHeight)
  const drawW = Math.round(origWidth * scale)
  const drawH = Math.round(origHeight * scale)
  const padX = Math.floor((size - drawW) / 2)
  const padY = Math.floor((size - drawH) / 2)

  ctx.fillStyle = 'rgb(114, 114, 114)'
  ctx.fillRect(0, 0, size, size)
  ctx.drawImage(bitmap, 0, 0, origWidth, origHeight, padX, padY, drawW, drawH)

  const imgData = ctx.getImageData(0, 0, size, size).data
  const hw = size * size
  const tensorData = new Float32Array(3 * hw)
  for (let i = 0; i < hw; i++) {
    const p = i * 4
    tensorData[i] = imgData[p] / 255
    tensorData[hw + i] = imgData[p + 1] / 255
    tensorData[2 * hw + i] = imgData[p + 2] / 255
  }

  return { tensorData, scale, padX, padY, origWidth, origHeight }
}

/**
 * Extract aspect-ratio-preserving crop padded with gray (128,128,128) to 224x224
 * so tall vehicles (e.g. Hong Kong Double-Decker Buses) are NEVER squashed!
 */
export async function letterboxCropSiglip(
  bitmap: ImageBitmap,
  bbox: BBoxNormalized,
  size = 256,
): Promise<SiglipCropResult> {
  const origW = bitmap.width
  const origH = bitmap.height

  // Add slight 4% context margin around vehicle bbox
  const bw = Math.max(0.01, bbox.x2 - bbox.x1)
  const bh = Math.max(0.01, bbox.y2 - bbox.y1)
  const padMarginX = bw * 0.04
  const padMarginY = bh * 0.04

  const sx = Math.max(0, Math.floor((bbox.x1 - padMarginX) * origW))
  const sy = Math.max(0, Math.floor((bbox.y1 - padMarginY) * origH))
  const ex = Math.min(origW, Math.ceil((bbox.x2 + padMarginX) * origW))
  const ey = Math.min(origH, Math.ceil((bbox.y2 + padMarginY) * origH))
  const sw = Math.max(2, ex - sx)
  const sh = Math.max(2, ey - sy)

  const { ctx } = getSiglipCanvas(size)
  const scale = Math.min(size / sw, size / sh)
  const drawW = Math.max(1, Math.round(sw * scale))
  const drawH = Math.max(1, Math.round(sh * scale))
  const padX = Math.floor((size - drawW) / 2)
  const padY = Math.floor((size - drawH) / 2)

  ctx.fillStyle = 'rgb(128, 128, 128)'
  ctx.fillRect(0, 0, size, size)
  ctx.drawImage(bitmap, sx, sy, sw, sh, padX, padY, drawW, drawH)

  const imgData = ctx.getImageData(0, 0, size, size).data
  const hw = size * size
  const tensorData = new Float32Array(3 * hw)

  for (let i = 0; i < hw; i++) {
    const p = i * 4
    tensorData[i] = imgData[p] / 127.5 - 1.0
    tensorData[hw + i] = imgData[p + 1] / 127.5 - 1.0
    tensorData[2 * hw + i] = imgData[p + 2] / 127.5 - 1.0
  }

  const cropBlob = await renderThumbnailBlob(bitmap, sx, sy, sw, sh)
  return { tensorData, cropBlob, sharpnessScore: 1 }
}

async function renderThumbnailBlob(
  bitmap: ImageBitmap,
  sx: number,
  sy: number,
  sw: number,
  sh: number,
): Promise<Blob> {
  const thumbScale = Math.min(1, 256 / Math.max(sw, sh))
  const tw = Math.max(8, Math.round(sw * thumbScale))
  const th = Math.max(8, Math.round(sh * thumbScale))
  if (!thumbCanvas) {
    thumbCanvas = new OffscreenCanvas(tw, th)
    thumbCtx = thumbCanvas.getContext('2d')
  } else {
    thumbCanvas.width = tw
    thumbCanvas.height = th
  }
  if (!thumbCtx) throw new Error('Thumbnail OffscreenCanvas 2D context unavailable')
  thumbCtx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, tw, th)
  return thumbCanvas.convertToBlob({ type: 'image/jpeg', quality: 0.78 })
}

export async function extractCropThumbnailOnly(
  bitmap: ImageBitmap,
  bbox: BBoxNormalized,
): Promise<Blob> {
  const origW = bitmap.width
  const origH = bitmap.height
  const bw = Math.max(0.01, bbox.x2 - bbox.x1)
  const bh = Math.max(0.01, bbox.y2 - bbox.y1)
  const padMarginX = bw * 0.04
  const padMarginY = bh * 0.04

  const sx = Math.max(0, Math.floor((bbox.x1 - padMarginX) * origW))
  const sy = Math.max(0, Math.floor((bbox.y1 - padMarginY) * origH))
  const ex = Math.min(origW, Math.ceil((bbox.x2 + padMarginX) * origW))
  const ey = Math.min(origH, Math.ceil((bbox.y2 + padMarginY) * origH))
  const sw = Math.max(2, ex - sx)
  const sh = Math.max(2, ey - sy)
  return renderThumbnailBlob(bitmap, sx, sy, sw, sh)
}
