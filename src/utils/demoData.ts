import { l2Normalize } from '../ai/classifier'
import textEmbeddingsJson from '../data/hkTextEmbeddings.json'
import {
  clearSessionEventsAndTrajectories,
  putCrops,
  putEvents,
  saveSession,
} from '../storage/db'
import type {
  CountEvent,
  DetectionLine,
  LocalCropRecord,
  SurveySession,
} from '../types/survey'
import { DEFAULT_PCU_FACTORS, HK_CLASS_MAP, type HkClassId, type YoloCoarseClass } from '../types/taxonomy'

interface TextEmbeddingsData {
  classes: Record<HkClassId, { embeddings: number[][] }>
}
const TEXT_EMB = textEmbeddingsJson as unknown as TextEmbeddingsData

function seededRand(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0
    return s / 0x100000000
  }
}

function makeClusterableEmbedding(
  classId: HkClassId,
  clusterBias: number[],
  rand: () => number,
  noiseScale = 0.08,
): number[] {
  const base = TEXT_EMB.classes[classId]?.embeddings[0] || new Array(768).fill(0)
  const out = new Array<number>(768)
  for (let i = 0; i < 768; i++) {
    // Combine strong directional visual signature + text anchor so clusters have cosine > 0.85
    out[i] = base[i] * 0.45 + clusterBias[i] * 0.55 + (rand() - 0.5) * noiseScale
  }
  return l2Normalize(out)
}

function makeClusterBias(seed: number): number[] {
  const r = seededRand(seed)
  const arr = new Array<number>(768)
  for (let i = 0; i < 768; i++) {
    arr[i] = r() - 0.5
  }
  return l2Normalize(arr)
}

async function renderSyntheticVehicleCrop(
  classId: HkClassId,
  variantLabel: string,
  accentColor: string,
): Promise<Blob> {
  const w = 192
  const h = 128
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')
  if (!ctx) return new Blob([], { type: 'image/jpeg' })

  // Asphalt road backdrop
  ctx.fillStyle = '#334155'
  ctx.fillRect(0, 0, w, h)
  ctx.strokeStyle = '#94A3B8'
  ctx.setLineDash([12, 10])
  ctx.beginPath()
  ctx.moveTo(0, h * 0.82)
  ctx.lineTo(w, h * 0.82)
  ctx.stroke()
  ctx.setLineDash([])

  const meta = HK_CLASS_MAP[classId]
  const bodyColor =
    classId === 'Taxi'
      ? '#C83E37'
      : classId === 'PLB'
        ? '#F4E8C1'
        : classId === 'DB'
          ? '#DC2626'
          : classId === 'SB'
            ? '#059669'
            : classId === 'LGV'
              ? '#F8FAFC'
              : classId === 'MGV' || classId === 'HGV'
                ? '#D97706'
                : accentColor

  if (classId === 'DB') {
    // Double-decker bus silhouette
    ctx.fillStyle = bodyColor
    ctx.fillRect(28, 18, 136, 86)
    ctx.fillStyle = '#1E293B'
    ctx.fillRect(36, 26, 120, 24)
    ctx.fillRect(36, 58, 120, 22)
    ctx.fillStyle = '#0F172A'
    ctx.beginPath()
    ctx.arc(54, 106, 10, 0, Math.PI * 2)
    ctx.arc(138, 106, 10, 0, Math.PI * 2)
    ctx.fill()
  } else if (classId === 'Ped') {
    // Pedestrian silhouette
    ctx.fillStyle = '#E2E8F0'
    ctx.beginPath()
    ctx.arc(96, 30, 12, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = '#0F766E'
    ctx.fillRect(82, 44, 28, 42)
    ctx.fillStyle = '#1E293B'
    ctx.fillRect(84, 86, 10, 26)
    ctx.fillRect(98, 86, 10, 26)
  } else if (classId === 'PLB') {
    // HK Minibus (cream body + green or red roof stripe)
    ctx.fillStyle = bodyColor
    ctx.fillRect(32, 38, 128, 62)
    ctx.fillStyle = variantLabel.includes('紅') ? '#DC2626' : '#059669'
    ctx.fillRect(32, 38, 128, 14)
    ctx.fillStyle = '#1E293B'
    ctx.fillRect(42, 56, 108, 18)
    ctx.fillStyle = '#0F172A'
    ctx.beginPath()
    ctx.arc(58, 102, 9, 0, Math.PI * 2)
    ctx.arc(134, 102, 9, 0, Math.PI * 2)
    ctx.fill()
  } else {
    // Car / Taxi / Van / Truck silhouette
    const isTruck = classId === 'MGV' || classId === 'HGV'
    const topY = isTruck ? 32 : 48
    ctx.fillStyle = bodyColor
    ctx.fillRect(34, topY, 124, 100 - topY)
    if (classId === 'Taxi') {
      ctx.fillStyle = '#E2E8F0'
      ctx.fillRect(58, 38, 76, 12)
      ctx.fillStyle = '#FACC15'
      ctx.fillRect(86, 31, 20, 7)
    }
    ctx.fillStyle = '#1E293B'
    ctx.fillRect(46, topY + 8, 96, 18)
    ctx.fillStyle = '#0F172A'
    ctx.beginPath()
    ctx.arc(60, 102, 9, 0, Math.PI * 2)
    ctx.arc(132, 102, 9, 0, Math.PI * 2)
    ctx.fill()
  }

  // Stamp subtle label tag
  ctx.fillStyle = 'rgba(15, 23, 42, 0.78)'
  ctx.fillRect(6, 6, 86, 20)
  ctx.fillStyle = '#F8FAFC'
  ctx.font = 'bold 11px sans-serif'
  ctx.fillText(`${meta.code} • ${variantLabel}`, 11, 20)

  return await new Promise<Blob>((resolve) => {
    canvas.toBlob((blob) => resolve(blob || new Blob([], { type: 'image/jpeg' })), 'image/jpeg', 0.8)
  })
}

export async function createDemoSurveySession(): Promise<{
  session: SurveySession
  events: CountEvent[]
  crops: LocalCropRecord[]
}> {
  const sessionId = 'demo_nathan_rd_am_peak'
  // Use today's date at 07:30 local time
  const startDate = new Date()
  startDate.setHours(7, 30, 0, 0)
  const startTimeMs = startDate.getTime()

  const lines: DetectionLine[] = [
    {
      id: 'line_nb',
      name: '彌敦道北行線 (NB)',
      p1: { x: 0.14, y: 0.56 },
      p2: { x: 0.46, y: 0.56 },
      dirABLabel: '北行 (往太子)',
      dirBALabel: '南行 (往尖沙咀)',
      filter: 'vehicles',
      color: '#1D4ED8',
      enabled: true,
    },
    {
      id: 'line_sb',
      name: '彌敦道南行線 (SB)',
      p1: { x: 0.52, y: 0.58 },
      p2: { x: 0.82, y: 0.58 },
      dirABLabel: '南行 (往尖沙咀)',
      dirBALabel: '北行 (往太子)',
      filter: 'vehicles',
      color: '#D97706',
      enabled: true,
    },
    {
      id: 'line_ped',
      name: '東側行人路 (Sidewalk)',
      p1: { x: 0.84, y: 0.42 },
      p2: { x: 0.96, y: 0.72 },
      dirABLabel: '南向行人',
      dirBALabel: '北向行人',
      filter: 'pedestrians',
      color: '#0F766E',
      enabled: true,
    },
  ]

  const session: SurveySession = {
    id: sessionId,
    name: '示範專案：旺角彌敦道早高峰交通調查 (07:30–09:30)',
    location: '彌敦道近旺角道 (Nathan Rd / Mong Kok Rd)',
    surveyor: '陳大文 (示範數據)',
    startTimeMs,
    clips: [
      {
        id: 'demo_clip_1',
        name: 'GOPR0101_0730_0830.MP4',
        sizeBytes: 1_842_000_000,
        durationSec: 3600,
        width: 1920,
        height: 1080,
        offsetSec: 0,
        lastModified: startTimeMs,
      },
      {
        id: 'demo_clip_2',
        name: 'GOPR0102_0830_0930.MP4',
        sizeBytes: 1_815_000_000,
        durationSec: 3600,
        width: 1920,
        height: 1080,
        offsetSec: 3600,
        lastModified: startTimeMs + 3600_000,
      },
    ],
    lines,
    wholeFrameFallback: false,
    sampleFps: 5,
    yoloVariant: 'yolov10n',
    confidenceThreshold: 0.62,
    yoloConfThreshold: 0.28,
    stabilizeCamera: true,
    pcuFactors: { ...DEFAULT_PCU_FACTORS },
    status: 'completed',
    isDemo: true,
    createdAt: Date.now(),
    updatedAt: Date.now(),
  }

  const rand = seededRand(20261217)

  // Clear previous demo artifacts cleanly
  await clearSessionEventsAndTrajectories(sessionId)

  // Biases for coherent visual clusters
  const biasPlbGreen = makeClusterBias(101)
  const biasPlbRed = makeClusterBias(102)
  const biasTaxi = makeClusterBias(103)
  const biasLgv = makeClusterBias(104)
  const biasDb = makeClusterBias(105)
  const biasPc = makeClusterBias(106)

  // Pre-render reusable crop blobs per visual archetype for fast generation
  const cropCache = new Map<string, Blob>()
  const archetypes: Array<[string, HkClassId, string, string]> = [
    ['PC', 'PC', '私家車', '#2563EB'],
    ['Taxi', 'Taxi', '紅的', '#C83E37'],
    ['PLB_green', 'PLB', '綠頂小巴', '#0F766E'],
    ['PLB_red', 'PLB', '紅頂小巴', '#DC2626'],
    ['LGV', 'LGV', '白色客貨車', '#64748B'],
    ['MGV', 'MGV', '中型密斗', '#B45309'],
    ['HGV', 'HGV', '重型貨櫃', '#7C2D12'],
    ['SB', 'SB', '單層巴士', '#047857'],
    ['DB', 'DB', '雙層巴士', '#D97706'],
    ['MC', 'MC', '電單車', '#4338CA'],
    ['Cycle', 'Cycle', '單車', '#0D9488'],
    ['Ped', 'Ped', '行人', '#475569'],
  ]
  for (const [k, cid, lbl, col] of archetypes) {
    cropCache.set(k, await renderSyntheticVehicleCrop(cid, lbl, col))
  }

  // Realistic 8 x 15-min wave (07:30 -> 09:30), peaking 08:15–09:15 (bins 3,4,5,6)
  const binScales = [0.68, 0.85, 0.96, 1.18, 1.32, 1.26, 1.12, 0.82]

  const baseVehicleMix: Array<{
    classId: HkClassId
    yoloClass: YoloCoarseClass
    weight: number
    bias?: number[]
    cropKey: string
  }> = [
    { classId: 'PC', yoloClass: 'car', weight: 28, bias: biasPc, cropKey: 'PC' },
    { classId: 'Taxi', yoloClass: 'car', weight: 24, bias: biasTaxi, cropKey: 'Taxi' },
    { classId: 'PLB', yoloClass: 'bus', weight: 10, bias: biasPlbGreen, cropKey: 'PLB_green' },
    { classId: 'LGV', yoloClass: 'car', weight: 14, bias: biasLgv, cropKey: 'LGV' },
    { classId: 'MGV', yoloClass: 'truck', weight: 5, bias: biasLgv, cropKey: 'MGV' },
    { classId: 'HGV', yoloClass: 'truck', weight: 2, bias: biasLgv, cropKey: 'HGV' },
    { classId: 'SB', yoloClass: 'bus', weight: 3, bias: biasDb, cropKey: 'SB' },
    { classId: 'DB', yoloClass: 'bus', weight: 11, bias: biasDb, cropKey: 'DB' },
    { classId: 'MC', yoloClass: 'motorcycle', weight: 5, cropKey: 'MC' },
    { classId: 'Cycle', yoloClass: 'bicycle', weight: 2, cropKey: 'Cycle' },
  ]
  const totalVehWeight = baseVehicleMix.reduce((a, b) => a + b.weight, 0)

  const events: CountEvent[] = []
  const crops: LocalCropRecord[] = []
  let seq = 1

  for (let bin = 0; bin < 8; bin++) {
    const scale = binScales[bin]
    const vehTarget = Math.round(95 * scale)
    const pedTarget = Math.round(52 * scale)

    // Vehicles across NB and SB
    for (let i = 0; i < vehTarget; i++) {
      let r = rand() * totalVehWeight
      let picked = baseVehicleMix[0]
      for (const m of baseVehicleMix) {
        r -= m.weight
        if (r <= 0) {
          picked = m
          break
        }
      }

      const secInBin = Math.floor(rand() * 890)
      const stitchedTimeSec = bin * 900 + secInBin
      const clipIndex = stitchedTimeSec >= 3600 ? 1 : 0
      const clipTimeSec = stitchedTimeSec - clipIndex * 3600
      const isNb = rand() < 0.54
      const line = isNb ? lines[0] : lines[1]

      const evId = `demo_ev_${seq++}`
      const cropId = `demo_crop_${evId}`
      const conf = Number((0.68 + rand() * 0.28).toFixed(3))
      const emb = picked.bias
        ? makeClusterableEmbedding(picked.classId, picked.bias, rand, 0.08)
        : undefined

      events.push({
        id: evId,
        sessionId,
        clipIndex,
        clipTimeSec,
        stitchedTimeSec,
        realTimestampMs: startTimeMs + stitchedTimeSec * 1000,
        lineId: line.id,
        lineName: line.name,
        direction: 'AB',
        directionLabel: line.dirABLabel,
        trackId: seq,
        classId: picked.classId,
        yoloClass: picked.yoloClass,
        yoloConfidence: Number((0.78 + rand() * 0.18).toFixed(3)),
        confidence: conf,
        margin: Number((0.12 + rand() * 0.35).toFixed(3)),
        embedding: emb,
        needsReview: false,
        reviewed: false,
        deleted: false,
        source: 'ai',
        cropId: seq <= 140 ? cropId : undefined,
        bbox: isNb
          ? { x1: 0.22, y1: 0.44, x2: 0.36, y2: 0.62 }
          : { x1: 0.58, y1: 0.46, x2: 0.72, y2: 0.65 },
        createdAt: startTimeMs + stitchedTimeSec * 1000,
      })

      if (seq <= 140) {
        const blob = cropCache.get(picked.cropKey)!
        crops.push({
          id: cropId,
          sessionId,
          eventId: evId,
          clipIndex,
          clipTimeSec,
          blob,
          frameBbox: { x1: 0.22, y1: 0.44, x2: 0.36, y2: 0.62 },
          frameWidth: 1920,
          frameHeight: 1080,
          classId: picked.classId,
          createdAt: startTimeMs,
        })
      }
    }

    // Pedestrians
    for (let i = 0; i < pedTarget; i++) {
      const secInBin = Math.floor(rand() * 890)
      const stitchedTimeSec = bin * 900 + secInBin
      const clipIndex = stitchedTimeSec >= 3600 ? 1 : 0
      const clipTimeSec = stitchedTimeSec - clipIndex * 3600
      const dir = rand() < 0.5 ? 'AB' : 'BA'
      const line = lines[2]
      const evId = `demo_ev_${seq++}`

      events.push({
        id: evId,
        sessionId,
        clipIndex,
        clipTimeSec,
        stitchedTimeSec,
        realTimestampMs: startTimeMs + stitchedTimeSec * 1000,
        lineId: line.id,
        lineName: line.name,
        direction: dir,
        directionLabel: dir === 'AB' ? line.dirABLabel : line.dirBALabel,
        trackId: seq,
        classId: 'Ped',
        yoloClass: 'person',
        yoloConfidence: Number((0.76 + rand() * 0.2).toFixed(3)),
        confidence: Number((0.82 + rand() * 0.15).toFixed(3)),
        margin: 0.85,
        needsReview: false,
        reviewed: false,
        deleted: false,
        source: 'ai',
        bbox: { x1: 0.86, y1: 0.48, x2: 0.91, y2: 0.68 },
        createdAt: startTimeMs + stitchedTimeSec * 1000,
      })
    }
  }

  // Inject 18 coherent "needsReview" uncertain HK vehicles across 3 crisp clusters
  // so Cluster Batch Review + Instant Fingerprint Learning + Live Re-scoring can be tested immediately!
  const uncertainBatches: Array<{
    count: number
    initialGuess: HkClassId
    yoloClass: YoloCoarseClass
    bias: number[]
    cropKey: string
  }> = [
    { count: 7, initialGuess: 'LGV', yoloClass: 'bus', bias: biasPlbRed, cropKey: 'PLB_red' },
    { count: 6, initialGuess: 'PC', yoloClass: 'car', bias: biasTaxi, cropKey: 'Taxi' },
    { count: 5, initialGuess: 'PC', yoloClass: 'car', bias: biasLgv, cropKey: 'LGV' },
  ]

  for (const batch of uncertainBatches) {
    for (let i = 0; i < batch.count; i++) {
      const bin = 3 + (i % 4)
      const stitchedTimeSec = bin * 900 + Math.floor(rand() * 840)
      const clipIndex = stitchedTimeSec >= 3600 ? 1 : 0
      const clipTimeSec = stitchedTimeSec - clipIndex * 3600
      const evId = `demo_uncertain_${seq++}`
      const cropId = `demo_crop_${evId}`
      const line = lines[i % 2]
      const emb = makeClusterableEmbedding(batch.initialGuess, batch.bias, rand, 0.015)

      events.push({
        id: evId,
        sessionId,
        clipIndex,
        clipTimeSec,
        stitchedTimeSec,
        realTimestampMs: startTimeMs + stitchedTimeSec * 1000,
        lineId: line.id,
        lineName: line.name,
        direction: 'AB',
        directionLabel: line.dirABLabel,
        trackId: seq,
        classId: batch.initialGuess,
        yoloClass: batch.yoloClass,
        yoloConfidence: 0.84,
        confidence: Number((0.46 + rand() * 0.11).toFixed(3)),
        margin: 0.03,
        embedding: emb,
        needsReview: true,
        reviewed: false,
        deleted: false,
        source: 'ai',
        cropId,
        bbox: { x1: 0.25, y1: 0.45, x2: 0.41, y2: 0.64 },
        createdAt: startTimeMs + stitchedTimeSec * 1000,
      })

      crops.push({
        id: cropId,
        sessionId,
        eventId: evId,
        clipIndex,
        clipTimeSec,
        blob: cropCache.get(batch.cropKey)!,
        frameBbox: { x1: 0.25, y1: 0.45, x2: 0.41, y2: 0.64 },
        frameWidth: 1920,
        frameHeight: 1080,
        classId: batch.initialGuess,
        createdAt: startTimeMs,
      })
    }
  }

  events.sort((a, b) => a.stitchedTimeSec - b.stitchedTimeSec)
  await saveSession(session)
  await putEvents(events)
  await putCrops(crops)

  return { session, events, crops }
}
