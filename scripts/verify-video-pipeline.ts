import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import * as ort from 'onnxruntime-web'
import sharp from 'sharp'
import { ByteTracker, type RawDetection } from '../src/ai/bytetrack.ts'
import { classifyWithHybridEngine, l2Normalize } from '../src/ai/classifier.ts'
import { checkLineCrossing } from '../src/ai/geometry.ts'
import {
  CameraStabilizer,
  STAB_H,
  STAB_W,
  computeEdgeMapFromRgba,
} from '../src/ai/stabilizer.ts'
import type { DetectionLine } from '../src/types/survey.ts'
import { COCO_TRAFFIC_ID_MAP } from '../src/types/taxonomy.ts'

const ROOT = path.resolve(import.meta.dirname, '..')
const MP4_PATH = path.join(ROOT, 'public', 'sample_traffic.mp4')
const MODELS_DIR = path.join(ROOT, 'public', 'models')
const ORT_DIR = path.join(ROOT, 'public', 'ort')
const TMP_FRAMES = '/tmp/hk_test_frames'

function rgbToNchwYolo(rgbBuf: Buffer, size = 640): Float32Array {
  const out = new Float32Array(3 * size * size)
  const hw = size * size
  for (let i = 0; i < hw; i++) {
    out[i] = rgbBuf[i * 3] / 255
    out[hw + i] = rgbBuf[i * 3 + 1] / 255
    out[2 * hw + i] = rgbBuf[i * 3 + 2] / 255
  }
  return out
}

function rgbToNchwSiglip(rgbBuf: Buffer, size = 256): Float32Array {
  const out = new Float32Array(3 * size * size)
  const hw = size * size
  for (let i = 0; i < hw; i++) {
    out[i] = rgbBuf[i * 3] / 127.5 - 1.0
    out[hw + i] = rgbBuf[i * 3 + 1] / 127.5 - 1.0
    out[2 * hw + i] = rgbBuf[i * 3 + 2] / 127.5 - 1.0
  }
  return out
}

async function main() {
  fs.rmSync(TMP_FRAMES, { recursive: true, force: true })
  fs.mkdirSync(TMP_FRAMES, { recursive: true })

  try {
    execFileSync(
      'python3',
      [
        '-c',
        `
import av, os
c = av.open(${JSON.stringify(MP4_PATH)})
stream = c.streams.video[0]
fps = float(stream.average_rate or 12)
step = 1.0 / 8.0
next_t = 0.0
idx = 0
for frame in c.decode(video=0):
  t = float(frame.pts * stream.time_base) if frame.pts is not None else idx / fps
  if t + 1e-6 >= next_t:
    frame.to_image().save(os.path.join(${JSON.stringify(TMP_FRAMES)}, f"frame_{idx:03d}.png"))
    idx += 1
    next_t += step
print(f"Extracted {idx} frames")
      `.trim(),
      ],
      { stdio: 'inherit' },
    )

    const frameFiles = fs
      .readdirSync(TMP_FRAMES)
      .filter((f) => f.endsWith('.png'))
      .sort()
    assert.ok(frameFiles.length >= 10, `Expected >= 10 frames, got ${frameFiles.length}`)

    ort.env.wasm.numThreads = 4
    ort.env.wasm.wasmPaths = pathToFileURL(ORT_DIR).href + '/'

    const yolo = await ort.InferenceSession.create(path.join(MODELS_DIR, 'yolov10n.onnx'), {
      executionProviders: ['wasm'],
    })
    const siglip = await ort.InferenceSession.create(
      path.join(MODELS_DIR, 'siglip2_p32_vision.onnx'),
      { executionProviders: ['wasm'] },
    )

    const line: DetectionLine = {
      id: 'line_test',
      name: 'Sample Road Line',
      p1: { x: 0.1, y: 0.55 },
      p2: { x: 0.9, y: 0.55 },
      dirABLabel: 'Southbound',
      dirBALabel: 'Northbound',
      filter: 'all',
      color: '#1D4ED8',
      enabled: true,
    }

    const tracker = new ByteTracker({ highThresh: 0.36, lowThresh: 0.16, maxLostFrames: 18 })
    const stabilizer = new CameraStabilizer()
    const events: Array<{
      frame: string
      trackId: number
      yoloClass: string
      classId: string
      confidence: number
      direction: string
    }> = []

    for (const file of frameFiles) {
      const fpath = path.join(TMP_FRAMES, file)
      const imgBuf = fs.readFileSync(fpath)
      const meta = await sharp(imgBuf).metadata()
      const origW = meta.width || 960
      const origH = meta.height || 540

      const scale = Math.min(640 / origW, 640 / origH)
      const padX = Math.floor((640 - Math.round(origW * scale)) / 2)
      const padY = Math.floor((640 - Math.round(origH * scale)) / 2)

      const yoloRgb = await sharp(imgBuf)
        .resize(640, 640, { fit: 'contain', background: { r: 114, g: 114, b: 114 } })
        .removeAlpha()
        .raw()
        .toBuffer()

      const yRes = await yolo.run({
        images: new ort.Tensor('float32', rgbToNchwYolo(yoloRgb, 640), [1, 3, 640, 640]),
      })
      const outData = yRes.output0.data as Float32Array
      const rawDets: RawDetection[] = []
      for (let i = 0; i < 300; i++) {
        const off = i * 6
        const score = outData[off + 4]
        const clsId = Math.round(outData[off + 5])
        const yoloClass = COCO_TRAFFIC_ID_MAP[clsId]
        if (score >= 0.25 && yoloClass) {
          const x1 = Math.max(0, Math.min(1, (outData[off] - padX) / scale / origW))
          const y1 = Math.max(0, Math.min(1, (outData[off + 1] - padY) / scale / origH))
          const x2 = Math.max(0, Math.min(1, (outData[off + 2] - padX) / scale / origW))
          const y2 = Math.max(0, Math.min(1, (outData[off + 3] - padY) / scale / origH))
          if (x2 - x1 > 0.01 && y2 - y1 > 0.01) {
            rawDets.push({ bbox: { x1, y1, x2, y2 }, yoloClass, score })
          }
        }
      }

      const stabRgba = await sharp(imgBuf)
        .resize(STAB_W, STAB_H, { fit: 'fill' })
        .ensureAlpha()
        .raw()
        .toBuffer()
      const edgeMap = computeEdgeMapFromRgba(new Uint8ClampedArray(stabRgba), STAB_W, STAB_H)
      const offset = stabilizer.estimateFromEdgeMap(
        edgeMap,
        rawDets.map((d) => d.bbox),
      )

      const stabDets: RawDetection[] = rawDets.map((d) => ({
        ...d,
        bbox: {
          x1: d.bbox.x1 - offset.dx,
          y1: d.bbox.y1 - offset.dy,
          x2: d.bbox.x2 - offset.dx,
          y2: d.bbox.y2 - offset.dy,
        },
      }))

      const { activeTracks } = tracker.update(stabDets)
      for (const track of activeTracks) {
        if (track.hits < 2 || track.countedLines.has(line.id)) continue
        const dir = checkLineCrossing(track.prevAnchor, track.currAnchor, line)
        if (!dir) continue
        track.countedLines.add(line.id)

        let emb: number[] | undefined
        if (track.yoloClass !== 'person') {
          const sx = Math.max(0, Math.floor((track.bbox.x1 + offset.dx) * origW))
          const sy = Math.max(0, Math.floor((track.bbox.y1 + offset.dy) * origH))
          const ex = Math.min(origW, Math.ceil((track.bbox.x2 + offset.dx) * origW))
          const ey = Math.min(origH, Math.ceil((track.bbox.y2 + offset.dy) * origH))
          const cropRgb = await sharp(imgBuf)
            .extract({ left: sx, top: sy, width: Math.max(2, ex - sx), height: Math.max(2, ey - sy) })
            .resize(256, 256, { fit: 'contain', background: { r: 128, g: 128, b: 128 } })
            .removeAlpha()
            .raw()
            .toBuffer()
          const sRes = await siglip.run({
            pixel_values: new ort.Tensor('float32', rgbToNchwSiglip(cropRgb, 256), [1, 3, 256, 256]),
          })
          emb = l2Normalize(sRes.pooler_output.data as Float32Array)
        }

        const classified = classifyWithHybridEngine({
          embedding: emb,
          yoloClass: track.yoloClass,
          yoloConfidence: track.yoloScore,
          bbox: track.bbox,
          bank: [],
          confidenceThreshold: 0.62,
        })

        events.push({
          frame: file,
          trackId: track.trackId,
          yoloClass: track.yoloClass,
          classId: classified.classId,
          confidence: classified.confidence,
          direction: dir,
        })
      }
    }

    console.log('Detected video crossing events:', events)
    assert.ok(events.length >= 1, 'Expected at least 1 real crossing event in sample_traffic.mp4')
    console.log('[verify-video-pipeline] PASSED!')
  } finally {
    fs.rmSync(TMP_FRAMES, { recursive: true, force: true })
  }
}

main().catch((err) => {
  console.error('[verify-video-pipeline] FAILED:', err)
  process.exit(1)
})
