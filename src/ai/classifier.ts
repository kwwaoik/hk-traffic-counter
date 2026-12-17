import textEmbeddingsJson from '../data/hkTextEmbeddings.json'
import type { BBoxNormalized, CountEvent, FingerprintExemplar } from '../types/survey'
import { HK_CLASSES, HK_CLASS_MAP, type HkClassId, type YoloCoarseClass } from '../types/taxonomy'

interface TextEmbeddingsData {
  modelId: string
  encoder: string
  embeddingDim: number
  classes: Record<HkClassId, { prompts: string[]; embeddings: number[][] }>
}

const TEXT_EMB = textEmbeddingsJson as unknown as TextEmbeddingsData

export interface ClassificationResult {
  classId: HkClassId
  confidence: number
  margin: number
  needsReview: boolean
  topCandidates: Array<{ classId: HkClassId; prob: number }>
}

export function l2Normalize(vec: ArrayLike<number>): number[] {
  let normSq = 0
  for (let i = 0; i < vec.length; i++) {
    normSq += vec[i] * vec[i]
  }
  const norm = Math.sqrt(normSq) || 1
  const out = new Array<number>(vec.length)
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] / norm
  }
  return out
}

export function averageEmbeddings(vectors: number[][]): number[] {
  if (vectors.length === 0) return []
  const dim = vectors[0].length
  const acc = new Float64Array(dim)
  for (const vec of vectors) {
    for (let i = 0; i < dim; i++) {
      acc[i] += vec[i]
    }
  }
  return l2Normalize(acc)
}

export function cosineSimilarity(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const len = Math.min(a.length, b.length)
  let dot = 0
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i]
  }
  return dot
}

function softmaxScores(logits: Record<HkClassId, number>, candidates: HkClassId[]): Record<HkClassId, number> {
  let maxLogit = -Infinity
  for (const cid of candidates) {
    if (logits[cid] > maxLogit) maxLogit = logits[cid]
  }
  let sum = 0
  const exps: Partial<Record<HkClassId, number>> = {}
  for (const cid of candidates) {
    const val = Math.exp(Math.max(-40, Math.min(40, logits[cid] - maxLogit)))
    exps[cid] = val
    sum += val
  }
  const probs = {} as Record<HkClassId, number>
  for (const cid of candidates) {
    probs[cid] = (exps[cid] ?? 0) / (sum || 1)
  }
  return probs
}

export function getCandidateClasses(yoloClass: YoloCoarseClass): HkClassId[] {
  if (yoloClass === 'person') return ['Ped']
  if (yoloClass === 'motorcycle') return ['MC', 'Cycle']
  if (yoloClass === 'bicycle') return ['Cycle', 'MC']
  // Vehicles (car, bus, truck) -> evaluate all 8 motorized road vehicle classes
  return ['PC', 'Taxi', 'PLB', 'LGV', 'MGV', 'HGV', 'SB', 'DB']
}

export function classifyWithHybridEngine(params: {
  embedding?: number[]
  yoloClass: YoloCoarseClass
  yoloConfidence: number
  bbox: BBoxNormalized
  bank: FingerprintExemplar[]
  confidenceThreshold: number
}): ClassificationResult {
  const { embedding, yoloClass, yoloConfidence, bbox, bank, confidenceThreshold } = params

  // Fast path for Pedestrians when no embedding or YOLO person
  if (yoloClass === 'person' || !embedding || embedding.length === 0) {
    const fallbackClass: HkClassId =
      yoloClass === 'person'
        ? 'Ped'
        : yoloClass === 'motorcycle'
          ? 'MC'
          : yoloClass === 'bicycle'
            ? 'Cycle'
            : yoloClass === 'bus'
              ? 'DB'
              : yoloClass === 'truck'
                ? 'MGV'
                : 'PC'
    const conf = yoloClass === 'person' ? Math.max(0.7, yoloConfidence) : yoloConfidence * 0.7
    return {
      classId: fallbackClass,
      confidence: Number(conf.toFixed(4)),
      margin: yoloClass === 'person' ? 0.8 : 0.04,
      needsReview: yoloClass === 'person' ? conf < confidenceThreshold : true,
      topCandidates: [{ classId: fallbackClass, prob: conf }],
    }
  }

  const candidates = getCandidateClasses(yoloClass)
  const normEmb = l2Normalize(embedding)
  const bw = Math.max(1e-4, bbox.x2 - bbox.x1)
  const bh = Math.max(1e-4, bbox.y2 - bbox.y1)
  const aspect = bh / bw

  // 1. Zero-shot SigLIP2 text prompt similarity + YOLO coarse + aspect priors
  const zeroLogits = {} as Record<HkClassId, number>
  for (const cid of candidates) {
    const meta = HK_CLASS_MAP[cid]
    const promptVecs = TEXT_EMB.classes[cid]?.embeddings || []
    let sims: number[] = promptVecs.map((pv) => cosineSimilarity(normEmb, pv))
    sims.sort((a, b) => b - a)
    const rawSim = sims.length >= 2 ? (sims[0] * 0.65 + sims[1] * 0.35) : (sims[0] ?? 0)

    let prior = 0
    if (meta.primaryYolo.includes(yoloClass)) {
      prior += 0.018
    } else if (meta.compatibleYolo.includes(yoloClass)) {
      prior += 0.004
    } else {
      prior -= 0.04
    }

    const [minA, maxA] = meta.typicalAspectRange
    if (aspect >= minA && aspect <= maxA) {
      prior += 0.006
    }

    // Scale raw SigLIP2 cosine delta into sharp softmax logits
    zeroLogits[cid] = (rawSim + prior) * 35
  }
  const pZero = softmaxScores(zeroLogits, candidates)

  // 2. k-NN Fingerprint Bank matching
  const candidateSet = new Set(candidates)
  const scoredExemplars = bank
    .filter((ex) => candidateSet.has(ex.classId) && ex.embedding.length === normEmb.length)
    .map((ex) => ({
      ex,
      sim: cosineSimilarity(normEmb, ex.embedding),
    }))
    .sort((a, b) => b.sim - a.sim)

  const topK = scoredExemplars.slice(0, 5)
  const topBankSim = topK[0]?.sim ?? 0

  let finalProbs: Record<HkClassId, number>
  if (topK.length > 0 && topBankSim >= 0.56) {
    const bankWeights = {} as Record<HkClassId, number>
    for (const cid of candidates) bankWeights[cid] = 1e-4

    for (const item of topK) {
      if (item.sim < 0.52) continue
      const w = Math.exp(18 * (item.sim - topBankSim)) * item.sim
      bankWeights[item.ex.classId] += w
    }
    let bankSum = 0
    for (const cid of candidates) bankSum += bankWeights[cid]
    const pBank = {} as Record<HkClassId, number>
    for (const cid of candidates) pBank[cid] = bankWeights[cid] / (bankSum || 1)

    // Smoothly increase trust in Fingerprint Bank as matching samples accumulate
    const matchingNeighbors = topK.filter((x) => x.sim >= 0.72).length
    const simStrength = Math.max(0, Math.min(1, (topBankSim - 0.56) / 0.28))
    const alpha = Math.min(0.92, (0.35 + (matchingNeighbors / 5) * 0.57) * simStrength)

    finalProbs = {} as Record<HkClassId, number>
    let total = 0
    for (const cid of candidates) {
      finalProbs[cid] = (1 - alpha) * pZero[cid] + alpha * pBank[cid]
      total += finalProbs[cid]
    }
    for (const cid of candidates) finalProbs[cid] /= total || 1
  } else {
    finalProbs = pZero
  }

  const ranked = candidates
    .map((cid) => ({ classId: cid, prob: finalProbs[cid] }))
    .sort((a, b) => b.prob - a.prob)

  const top1 = ranked[0]
  const top2 = ranked[1]
  const confidence = top1 ? top1.prob : 0
  const margin = top1 && top2 ? top1.prob - top2.prob : confidence

  // Also ensure direct strong k-NN hit (>= 0.86) can boost confidence cleanly
  const boostedConf =
    topBankSim >= 0.86 && topK[0]?.ex.classId === top1.classId
      ? Math.max(confidence, Math.min(0.98, topBankSim))
      : confidence

  const needsReview = boostedConf < confidenceThreshold || margin < 0.05

  return {
    classId: top1.classId,
    confidence: Number(boostedConf.toFixed(4)),
    margin: Number(margin.toFixed(4)),
    needsReview,
    topCandidates: ranked.slice(0, 3),
  }
}

export function reclassifyUnreviewedEvents(
  events: CountEvent[],
  bank: FingerprintExemplar[],
  confidenceThreshold: number,
): { updatedEvents: CountEvent[]; changedCount: number; newlyConfirmedCount: number } {
  let changedCount = 0
  let newlyConfirmedCount = 0
  const updatedEvents = events.map((ev) => {
    if (
      ev.deleted ||
      ev.reviewed ||
      !ev.needsReview ||
      ev.source !== 'ai' ||
      !ev.embedding ||
      ev.embedding.length === 0
    ) {
      return ev
    }
    const prevNeed = ev.needsReview
    const res = classifyWithHybridEngine({
      embedding: ev.embedding,
      yoloClass: ev.yoloClass,
      yoloConfidence: ev.yoloConfidence,
      bbox: ev.bbox,
      bank,
      confidenceThreshold,
    })
    if (
      res.classId !== ev.classId ||
      Math.abs(res.confidence - ev.confidence) > 0.005 ||
      res.needsReview !== prevNeed
    ) {
      changedCount++
      if (prevNeed && !res.needsReview) newlyConfirmedCount++
      return {
        ...ev,
        classId: res.classId,
        confidence: res.confidence,
        margin: res.margin,
        needsReview: res.needsReview,
      }
    }
    return ev
  })

  return { updatedEvents, changedCount, newlyConfirmedCount }
}

export function getAllHkClassIds(): HkClassId[] {
  return HK_CLASSES.map((c) => c.id)
}
