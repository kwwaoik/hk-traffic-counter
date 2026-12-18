import textEmbeddingsJson from '../data/hkTextEmbeddings.json'
import type { BBoxNormalized, CountEvent, FingerprintExemplar } from '../types/survey'
import { HK_CLASSES, type HkClassId, type YoloCoarseClass } from '../types/taxonomy'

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
  bankAssisted: boolean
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

function bankYoloPenalty(yoloClass: YoloCoarseClass, exClass: HkClassId): number {
  if (yoloClass === 'truck') {
    if (exClass === 'PC' || exClass === 'Taxi') return 0.12
    if (exClass === 'DB' || exClass === 'SB' || exClass === 'PLB') return 0.04
  } else if (yoloClass === 'car') {
    if (exClass === 'DB' || exClass === 'HGV') return 0.06
    if (exClass === 'SB' || exClass === 'MGV') return 0.03
  } else if (yoloClass === 'bus') {
    if (exClass === 'PC') return 0.04
  }
  return 0
}

export function classifyWithHybridEngine(params: {
  embedding?: number[]
  yoloClass: YoloCoarseClass
  yoloConfidence: number
  bbox: BBoxNormalized
  bank: FingerprintExemplar[]
  confidenceThreshold: number
}): ClassificationResult {
  const { embedding, yoloClass, yoloConfidence, bank, confidenceThreshold } = params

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
      bankAssisted: false,
      topCandidates: [{ classId: fallbackClass, prob: conf }],
    }
  }

  const candidates = getCandidateClasses(yoloClass)
  const normEmb = l2Normalize(embedding)

  // 1. Zero-shot SigLIP2 text prompt similarity + calibrated asymmetric YOLO priors
  const combinedLogits = {} as Record<HkClassId, number>
  for (const cid of candidates) {
    const promptVecs = TEXT_EMB.classes[cid]?.embeddings || []
    const sims: number[] = promptVecs.map((pv) => cosineSimilarity(normEmb, pv))
    sims.sort((a, b) => b - a)
    const rawSim = sims.length >= 2 ? sims[0] * 0.85 + sims[1] * 0.15 : (sims[0] ?? 0)

    let prior = 0
    if (yoloClass === 'car') {
      if (cid === 'DB' || cid === 'SB' || cid === 'HGV') prior = -0.02
      else if (cid === 'MGV') prior = -0.012
    } else if (yoloClass === 'truck') {
      if (cid === 'MGV' || cid === 'HGV') prior = 0.012
      else if (cid === 'LGV') prior = 0.006
      else if (cid === 'PC' || cid === 'Taxi') prior = -0.028
      else if (cid === 'DB' || cid === 'SB' || cid === 'PLB') prior = -0.014
    }

    // Scale raw SigLIP2 cosine delta into sharp softmax logits
    combinedLogits[cid] = (rawSim + prior) * 85
  }

  // 2. Open-world additive k-NN Fingerprint Bank evidence (never normalizes solely over bank classes)
  const BANK_SIM_FLOOR = 0.90
  const BANK_LOGIT_SCALE = 75
  const MAX_BANK_BONUS = 6.5

  const candidateSet = new Set(candidates)
  const perClassSims = new Map<HkClassId, number[]>()

  for (const ex of bank) {
    if (!candidateSet.has(ex.classId) || ex.embedding.length !== normEmb.length) continue
    const rawSim = cosineSimilarity(normEmb, ex.embedding)
    const effSim = rawSim - bankYoloPenalty(yoloClass, ex.classId)
    if (effSim <= BANK_SIM_FLOOR) continue
    const arr = perClassSims.get(ex.classId) || []
    arr.push(effSim)
    perClassSims.set(ex.classId, arr)
  }

  const classBestList: Array<{ cid: HkClassId; bestSim: number }> = []
  for (const [cid, sims] of perClassSims.entries()) {
    sims.sort((a, b) => b - a)
    const s1 = sims[0]
    const s2 = sims[1] ?? BANK_SIM_FLOOR
    const bonus = Math.min(
      MAX_BANK_BONUS,
      (s1 - BANK_SIM_FLOOR + 0.35 * Math.max(0, s2 - BANK_SIM_FLOOR)) * BANK_LOGIT_SCALE,
    )
    combinedLogits[cid] += bonus
    classBestList.push({ cid, bestSim: s1 })
  }
  classBestList.sort((a, b) => b.bestSim - a.bestSim)

  const bestBankClass = classBestList[0]?.cid ?? null
  const bestBankSim = classBestList[0]?.bestSim ?? 0
  const secondClassBankSim = classBestList[1]?.bestSim ?? 0

  const finalProbs = softmaxScores(combinedLogits, candidates)

  const ranked = candidates
    .map((cid) => ({ classId: cid, prob: finalProbs[cid] }))
    .sort((a, b) => b.prob - a.prob)

  const top1 = ranked[0]
  const top2 = ranked[1]
  const confidence = top1 ? top1.prob : 0
  const margin = top1 && top2 ? top1.prob - top2.prob : confidence

  const bankAssisted = bestBankClass === top1.classId && bestBankSim > BANK_SIM_FLOOR
  const cleanTwinHit =
    bankAssisted &&
    bestBankSim >= 0.935 &&
    bestBankSim - secondClassBankSim >= 0.025 &&
    margin >= 0.12

  const boostedConf = cleanTwinHit
    ? Math.max(confidence, Math.min(0.96, 0.72 + ((bestBankSim - 0.935) / 0.055) * 0.24))
    : confidence

  const needsReview = boostedConf < confidenceThreshold || margin < 0.08

  return {
    classId: top1.classId,
    confidence: Number(boostedConf.toFixed(4)),
    margin: Number(margin.toFixed(4)),
    needsReview,
    bankAssisted,
    topCandidates: ranked.slice(0, 3),
  }
}

export function reclassifyUnreviewedEvents(
  events: CountEvent[],
  bank: FingerprintExemplar[],
  confidenceThreshold: number,
  includeAllUnreviewedAi = false,
): { updatedEvents: CountEvent[]; changedCount: number; newlyConfirmedCount: number } {
  let changedCount = 0
  let newlyConfirmedCount = 0
  const updatedEvents = events.map((ev) => {
    if (
      ev.deleted ||
      ev.reviewed ||
      ev.source !== 'ai' ||
      !ev.embedding ||
      ev.embedding.length === 0 ||
      (!includeAllUnreviewedAi && !ev.needsReview && !ev.bankAssisted)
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
      res.needsReview !== prevNeed ||
      res.bankAssisted !== Boolean(ev.bankAssisted)
    ) {
      changedCount++
      if (prevNeed && !res.needsReview) newlyConfirmedCount++
      return {
        ...ev,
        classId: res.classId,
        confidence: res.confidence,
        margin: res.margin,
        needsReview: res.needsReview,
        bankAssisted: res.bankAssisted,
      }
    }
    return ev
  })

  return { updatedEvents, changedCount, newlyConfirmedCount }
}

export function getAllHkClassIds(): HkClassId[] {
  return HK_CLASSES.map((c) => c.id)
}
