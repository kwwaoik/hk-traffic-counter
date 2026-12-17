import fs from 'node:fs'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import * as ort from 'onnxruntime-web'
import sharp from 'sharp'

const ROOT = path.resolve(import.meta.dirname, '..')
const MODELS_DIR = path.join(ROOT, 'public', 'models')
const ORT_DIR = path.join(ROOT, 'public', 'ort')
const TEXT_EMB_PATH = path.join(ROOT, 'src', 'data', 'hkTextEmbeddings.json')

const COCO_CLASSES = {
  0: 'person',
  1: 'bicycle',
  2: 'car',
  3: 'motorcycle',
  5: 'bus',
  7: 'truck',
}

function l2Normalize(vec) {
  let sum = 0
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i]
  const norm = Math.sqrt(sum) || 1
  const out = new Float32Array(vec.length)
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm
  return out
}

function cosine(a, b) {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i] * b[i]
  return s
}

async function fetchWikimediaImage(query) {
  const cachePath = path.join('/tmp', `verify_${query.replace(/[^a-z0-9]/gi, '_')}.jpg`)
  if (fs.existsSync(cachePath) && fs.statSync(cachePath).size > 5000) {
    return { buffer: fs.readFileSync(cachePath), title: `cached:${query}`, url: cachePath }
  }
  const apiUrl = `https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch=${encodeURIComponent(
    query,
  )}&gsrlimit=3&prop=imageinfo&iiprop=url|mime&iiurlwidth=640&format=json`
  const res = await fetch(apiUrl, { headers: { 'User-Agent': 'Mozilla/5.0 (compatible; HKTrafficVerify)' } })
  if (!res.ok) throw new Error(`Wikimedia search failed: ${res.status}`)
  const data = await res.json()
  const pages = Object.values(data?.query?.pages || {})
  for (const p of pages) {
    const info = p.imageinfo?.[0]
    if (info && (info.mime === 'image/jpeg' || info.mime === 'image/png')) {
      const imgUrl = info.thumburl || info.url
      const imgRes = await fetch(imgUrl, { headers: { 'User-Agent': 'Mozilla/5.0 (compatible; HKTrafficVerify)' } })
      if (imgRes.ok) {
        const buffer = Buffer.from(await imgRes.arrayBuffer())
        fs.writeFileSync(cachePath, buffer)
        return { buffer, title: p.title, url: imgUrl }
      }
      console.warn(`Skipped ${imgUrl}: HTTP ${imgRes.status}`)
    }
  }
  throw new Error(`No image found for query: ${query}`)
}

function rgbBufferToNchwYolo(rgbBuf, size = 640) {
  const out = new Float32Array(3 * size * size)
  const hw = size * size
  for (let i = 0; i < hw; i++) {
    out[i] = rgbBuf[i * 3] / 255
    out[hw + i] = rgbBuf[i * 3 + 1] / 255
    out[2 * hw + i] = rgbBuf[i * 3 + 2] / 255
  }
  return out
}

function rgbBufferToNchwSiglip(rgbBuf, size = 224) {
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
  ort.env.wasm.numThreads = 4
  ort.env.wasm.wasmPaths = pathToFileURL(ORT_DIR).href + '/'

  if (!fs.existsSync(TEXT_EMB_PATH)) {
    throw new Error(`Missing ${TEXT_EMB_PATH}. Run generate-text-embeddings.mjs first.`)
  }
  const textEmb = JSON.parse(fs.readFileSync(TEXT_EMB_PATH, 'utf-8'))

  const yoloN = await ort.InferenceSession.create(path.join(MODELS_DIR, 'yolov10n.onnx'), {
    executionProviders: ['wasm'],
  })
  const yoloS = await ort.InferenceSession.create(path.join(MODELS_DIR, 'yolov10s.onnx'), {
    executionProviders: ['wasm'],
  })
  const siglip = await ort.InferenceSession.create(path.join(MODELS_DIR, 'siglip2_p32_vision.onnx'), {
    executionProviders: ['wasm'],
  })

  console.log('=== Model Signatures ===')
  console.log('yolov10n:', { inputs: yoloN.inputNames, outputs: yoloN.outputNames })
  console.log('yolov10s:', { inputs: yoloS.inputNames, outputs: yoloS.outputNames })
  console.log('siglip2_p32_vision:', { inputs: siglip.inputNames, outputs: siglip.outputNames })

  const testQueries = [
    { label: 'HK Red Taxi', query: 'Hong Kong taxi', expect: ['Taxi', 'PC'] },
    { label: 'HK Double Decker Bus', query: 'KMB double decker bus', expect: ['DB', 'SB'] },
    { label: 'HK Minibus', query: 'Hong Kong minibus', expect: ['PLB', 'LGV'] },
    { label: 'Street Bus + Pedestrians', directUrl: 'https://www.ultralytics.com/images/bus.jpg', expect: ['SB', 'DB', 'Ped'] },
  ]

  for (const item of testQueries) {
    console.log(`\n=== Testing real image: ${item.label} ===`)
    const img = item.directUrl
      ? {
          buffer: Buffer.from(await (await fetch(item.directUrl)).arrayBuffer()),
          title: item.directUrl,
          url: item.directUrl,
        }
      : await fetchWikimediaImage(item.query)
    console.log(`Fetched: ${img.title} (${img.buffer.length} bytes)`)

    const meta = await sharp(img.buffer).metadata()
    const yoloRgb = await sharp(img.buffer)
      .resize(640, 640, { fit: 'contain', background: { r: 114, g: 114, b: 114 } })
      .removeAlpha()
      .raw()
      .toBuffer()

    const yoloTensor = new ort.Tensor('float32', rgbBufferToNchwYolo(yoloRgb, 640), [1, 3, 640, 640])
    const tY0 = performance.now()
    const yoloRes = await yoloN.run({ images: yoloTensor })
    const yMs = performance.now() - tY0
    const outData = yoloRes.output0.data
    const dets = []
    for (let i = 0; i < 300; i++) {
      const off = i * 6
      const score = outData[off + 4]
      const clsId = Math.round(outData[off + 5])
      if (score >= 0.25 && COCO_CLASSES[clsId]) {
        dets.push({
          cls: COCO_CLASSES[clsId],
          score: Number(score.toFixed(3)),
          box640: [
            Math.round(outData[off]),
            Math.round(outData[off + 1]),
            Math.round(outData[off + 2]),
            Math.round(outData[off + 3]),
          ],
        })
      }
    }
    console.log(`YOLOv10n detections (${yMs.toFixed(0)}ms, ${meta.width}x${meta.height} -> 640x640):`, dets.slice(0, 5))
    if (dets.length === 0) {
      throw new Error(`Expected >= 1 traffic detection for ${item.label}, got 0`)
    }

    const topDet = dets[0]
    const scale = Math.min(640 / meta.width, 640 / meta.height)
    const padX = (640 - meta.width * scale) / 2
    const padY = (640 - meta.height * scale) / 2
    const x1 = Math.max(0, Math.floor((topDet.box640[0] - padX) / scale))
    const y1 = Math.max(0, Math.floor((topDet.box640[1] - padY) / scale))
    const x2 = Math.min(meta.width, Math.ceil((topDet.box640[2] - padX) / scale))
    const y2 = Math.min(meta.height, Math.ceil((topDet.box640[3] - padY) / scale))

    const cropRgb = await sharp(img.buffer)
      .extract({ left: x1, top: y1, width: Math.max(2, x2 - x1), height: Math.max(2, y2 - y1) })
      .resize(256, 256, { fit: 'contain', background: { r: 128, g: 128, b: 128 } })
      .removeAlpha()
      .raw()
      .toBuffer()

    const siglipTensor = new ort.Tensor('float32', rgbBufferToNchwSiglip(cropRgb, 256), [1, 3, 256, 256])
    const tS0 = performance.now()
    const sigRes = await siglip.run({ pixel_values: siglipTensor })
    const sMs = performance.now() - tS0
    const emb = l2Normalize(sigRes.pooler_output.data)
    console.log(`SigLIP2-p32 embedding (${sMs.toFixed(0)}ms): dim=${emb.length}`)
    if (emb.length !== 768) {
      throw new Error(`Expected 768-dim embedding, got ${emb.length}`)
    }

    const scores = Object.entries(textEmb.classes).map(([cid, info]) => {
      const sims = info.embeddings.map((te) => cosine(emb, te))
      const maxSim = Math.max(...sims)
      return { cid, maxSim: Number(maxSim.toFixed(4)) }
    })
    scores.sort((a, b) => b.maxSim - a.maxSim)
    console.log('SigLIP2 zero-shot top-4 similarities:', scores.slice(0, 4))
  }

  console.log('\n[verify-models] ALL MODEL CHECKS PASSED!')
}

main().catch((err) => {
  console.error('[verify-models] FAILED:', err)
  process.exit(1)
})
