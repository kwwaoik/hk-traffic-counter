import fs from 'node:fs'
import path from 'node:path'
import { pipeline } from 'node:stream/promises'
import { Readable } from 'node:stream'

const ROOT = path.resolve(import.meta.dirname, '..')
const MODELS_DIR = path.join(ROOT, 'public', 'models')
const ORT_DIR = path.join(ROOT, 'public', 'ort')

const MODELS = [
  {
    name: 'yolov10n.onnx',
    url: 'https://huggingface.co/onnx-community/yolov10n/resolve/main/onnx/model.onnx',
    minBytes: 5_000_000,
  },
  {
    name: 'yolov10s.onnx',
    url: 'https://huggingface.co/onnx-community/yolov10s/resolve/main/onnx/model.onnx',
    minBytes: 15_000_000,
  },
  {
    name: 'siglip2_p32_vision.onnx',
    url:
      process.env.SIGLIP_MODEL_URL ||
      'https://huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX/resolve/main/onnx/vision_model_int8.onnx',
    minBytes: 70_000_000,
  },
]

function copyOrtAssets() {
  const ortDist = path.join(ROOT, 'node_modules', 'onnxruntime-web', 'dist')
  if (!fs.existsSync(ortDist)) {
    throw new Error(`onnxruntime-web dist not found at ${ortDist}. Run npm install first.`)
  }
  fs.mkdirSync(ORT_DIR, { recursive: true })
  const entries = fs.readdirSync(ortDist)
  let copied = 0
  for (const file of entries) {
    if (file.startsWith('ort-wasm') && (file.endsWith('.wasm') || file.endsWith('.mjs'))) {
      fs.copyFileSync(path.join(ortDist, file), path.join(ORT_DIR, file))
      copied++
    }
  }
  console.log(`[download-models] Copied ${copied} ORT WASM/MJS runtime assets to public/ort/`)
}

async function downloadFile(url, destPath, minBytes) {
  if (fs.existsSync(destPath)) {
    const stat = fs.statSync(destPath)
    if (stat.size >= minBytes) {
      console.log(`[download-models] Cached ${path.basename(destPath)} (${(stat.size / 1e6).toFixed(2)} MB)`)
      return
    }
    fs.unlinkSync(destPath)
  }

  console.log(`[download-models] Downloading ${path.basename(destPath)} from ${url} ...`)
  const res = await fetch(url, { redirect: 'follow' })
  if (!res.ok || !res.body) {
    throw new Error(`Failed to download ${url}: HTTP ${res.status} ${res.statusText}`)
  }

  const tmpPath = `${destPath}.tmp`
  await pipeline(Readable.fromWeb(res.body), fs.createWriteStream(tmpPath))
  const stat = fs.statSync(tmpPath)
  if (stat.size < minBytes) {
    fs.unlinkSync(tmpPath)
    throw new Error(`Downloaded ${path.basename(destPath)} is unexpectedly small (${stat.size} bytes)`)
  }
  fs.renameSync(tmpPath, destPath)
  console.log(`[download-models] Saved ${path.basename(destPath)} (${(stat.size / 1e6).toFixed(2)} MB)`)
}

async function main() {
  copyOrtAssets()
  fs.mkdirSync(MODELS_DIR, { recursive: true })
  for (const model of MODELS) {
    await downloadFile(model.url, path.join(MODELS_DIR, model.name), model.minBytes)
  }
  console.log('[download-models] All assets ready.')
}

main().catch((err) => {
  console.error('[download-models] ERROR:', err)
  process.exit(1)
})
