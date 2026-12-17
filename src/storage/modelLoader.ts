import {
  clearLocalModels,
  getLocalModel,
  listLocalModels,
  saveLocalModel,
} from './db'

export const MODEL_CACHE_NAME = 'hk-traffic-models-v2'

export const REQUIRED_MODELS = [
  {
    file: 'yolov10n.onnx',
    labelZh: 'YOLOv10-n 極速偵測模型',
    labelEn: 'YOLOv10-n Fast Detector',
    approxMb: 9.4,
    requiredByDefault: true,
  },
  {
    file: 'yolov10s.onnx',
    labelZh: 'YOLOv10-s 高精準偵測模型 (可選)',
    labelEn: 'YOLOv10-s Accurate Detector (Optional)',
    approxMb: 29.2,
    requiredByDefault: false,
  },
  {
    file: 'siglip2_p32_vision.onnx',
    labelZh: 'SigLIP 2-p32 高速香港車種特徵模型',
    labelEn: 'SigLIP 2-p32 Fast Vision Encoder',
    approxMb: 95.9,
    requiredByDefault: true,
  },
] as const

export interface ModelStatusEntry {
  file: string
  source: 'local-import' | 'cache-api' | 'not-cached'
  sizeBytes?: number
}

export async function getModelCacheStatus(): Promise<ModelStatusEntry[]> {
  const local = await listLocalModels()
  const localMap = new Map(local.map((m) => [m.name, m.sizeBytes]))

  let cache: Cache | null = null
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(MODEL_CACHE_NAME)
    } catch {
      cache = null
    }
  }

  const results: ModelStatusEntry[] = []
  for (const m of REQUIRED_MODELS) {
    if (localMap.has(m.file)) {
      results.push({ file: m.file, source: 'local-import', sizeBytes: localMap.get(m.file) })
      continue
    }
    if (cache) {
      const url = resolveModelUrl(m.file)
      const match = await cache.match(url)
      if (match) {
        const len = Number(match.headers.get('Content-Length') || 0) || undefined
        results.push({ file: m.file, source: 'cache-api', sizeBytes: len })
        continue
      }
    }
    results.push({ file: m.file, source: 'not-cached' })
  }
  return results
}

export function resolveModelUrl(file: string, baseHref?: string): string {
  const base =
    baseHref ||
    (typeof window !== 'undefined' ? window.location.href : self.location.href)
  return new URL(`./models/${file}`, base).toString()
}

export async function loadModelBuffer(
  file: string,
  baseHref?: string,
  onProgress?: (loadedBytes: number, totalBytes: number) => void,
): Promise<{ buffer: ArrayBuffer; source: 'local-import' | 'cache-api' | 'network' }> {
  // 1. Check user-imported offline model in IndexedDB
  const local = await getLocalModel(file)
  if (local && local.buffer.byteLength > 1_000_000) {
    onProgress?.(local.buffer.byteLength, local.buffer.byteLength)
    return { buffer: local.buffer, source: 'local-import' }
  }

  const url = resolveModelUrl(file, baseHref)

  // 2. Check Cache API
  let cache: Cache | null = null
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(MODEL_CACHE_NAME)
      const cachedRes = await cache.match(url)
      if (cachedRes) {
        const buf = await cachedRes.arrayBuffer()
        if (buf.byteLength > 1_000_000) {
          onProgress?.(buf.byteLength, buf.byteLength)
          return { buffer: buf, source: 'cache-api' }
        }
      }
    } catch {
      cache = null
    }
  }

  // 3. Fetch from same-origin ./models/ with streaming progress
  let res: Response
  try {
    res = await fetch(url)
  } catch (err) {
    throw new Error(
      `無法下載模型 ${file}（可能被公司網絡防火牆攔截或處於離線狀態）。請打開「模型與離線匯入」手動匯入本機 .onnx 檔案。(${
        err instanceof Error ? err.message : String(err)
      })`,
    )
  }

  if (!res.ok) {
    throw new Error(
      `下載模型 ${file} 失敗 (HTTP ${res.status})。若網絡受限，請在「模型與離線匯入」手動匯入 .onnx 檔案。`,
    )
  }

  const totalBytes = Number(res.headers.get('Content-Length') || 0)
  if (!res.body) {
    const buf = await res.arrayBuffer()
    onProgress?.(buf.byteLength, buf.byteLength)
    if (cache) {
      await cache.put(url, new Response(buf.slice(0), { headers: { 'Content-Length': String(buf.byteLength) } })).catch(() => {})
    }
    return { buffer: buf, source: 'network' }
  }

  const reader = res.body.getReader()
  const chunks: Uint8Array[] = []
  let loaded = 0
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    if (value) {
      chunks.push(value)
      loaded += value.byteLength
      onProgress?.(loaded, totalBytes || loaded)
    }
  }

  const merged = new Uint8Array(loaded)
  let offset = 0
  for (const chunk of chunks) {
    merged.set(chunk, offset)
    offset += chunk.byteLength
  }

  const buffer = merged.buffer
  if (cache) {
    await cache
      .put(
        url,
        new Response(buffer.slice(0), {
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(buffer.byteLength),
          },
        }),
      )
      .catch(() => {})
  }

  return { buffer, source: 'network' }
}

export function inferModelTargetName(filename: string): string | null {
  const low = filename.toLowerCase()
  if (low.includes('yolov10s') || low === 'model_s.onnx') return 'yolov10s.onnx'
  if (low.includes('yolov10n') || low === 'model.onnx' || low.includes('yolo')) return 'yolov10n.onnx'
  if (low.includes('siglip') || low.includes('vision')) return 'siglip2_p32_vision.onnx'
  return null
}

export async function importLocalModelFile(file: File, explicitTargetName?: string): Promise<string> {
  const targetName = explicitTargetName || inferModelTargetName(file.name)
  if (!targetName) {
    throw new Error(
      `未能自動辨識模型檔案名稱「${file.name}」，請確保檔名包含 yolov10n / yolov10s / siglip2_p32_vision。`,
    )
  }
  const buffer = await file.arrayBuffer()
  if (buffer.byteLength < 1_000_000) {
    throw new Error(`檔案「${file.name}」過小 (${buffer.byteLength} bytes)，並非有效的 ONNX 模型檔。`)
  }
  await saveLocalModel({
    name: targetName,
    buffer,
    sizeBytes: buffer.byteLength,
    updatedAt: Date.now(),
  })
  return targetName
}

export async function clearAllModelCaches(): Promise<void> {
  await clearLocalModels()
  if (typeof caches !== 'undefined') {
    await caches.delete(MODEL_CACHE_NAME).catch(() => {})
  }
}
