import { cosineSimilarity, l2Normalize } from '../ai/classifier'
import type { FingerprintBankFile, FingerprintExemplar } from '../types/survey'
import { HK_CLASS_MAP, type HkClassId } from '../types/taxonomy'

export const CURRENT_BANK_ENCODER = 'siglip2-base-patch32-256'

export function buildBankExportPayload(
  exemplars: FingerprintExemplar[],
  bankName = 'HK Traffic Vision 團隊指紋庫',
): FingerprintBankFile {
  // Privacy guarantee: strip any non-numeric/image fields and keep strictly math vectors + labels
  const cleanExemplars: FingerprintExemplar[] = exemplars.map((ex) => ({
    id: ex.id,
    classId: ex.classId,
    embedding: l2Normalize(ex.embedding).map((v) => Number(v.toFixed(6))),
    yoloClass: ex.yoloClass,
    sourceLabel: ex.sourceLabel,
    createdAt: ex.createdAt,
  }))

  return {
    version: 1,
    bankName,
    updatedAt: new Date().toISOString(),
    encoder: CURRENT_BANK_ENCODER,
    embeddingDim: 768,
    exemplars: cleanExemplars,
  }
}

export function serializeBankJson(
  exemplars: FingerprintExemplar[],
  bankName?: string,
): string {
  return JSON.stringify(buildBankExportPayload(exemplars, bankName), null, 2)
}

export function parseBankJson(rawText: string): FingerprintBankFile {
  const data = JSON.parse(rawText) as Partial<FingerprintBankFile>
  if (!data || data.version !== 1 || !Array.isArray(data.exemplars)) {
    throw new Error('無效的指紋庫檔案格式（需要 version: 1 的 .hkbank.json）')
  }
  if (
    data.encoder &&
    data.encoder !== CURRENT_BANK_ENCODER &&
    data.exemplars.length > 0
  ) {
    throw new Error(
      `此指紋庫來自舊版視覺模型 (${data.encoder})，與新版 (${CURRENT_BANK_ENCODER}) 向量空間不相容，請勿混用以免降低準確度。`,
    )
  }
  const validExemplars: FingerprintExemplar[] = []
  for (const item of data.exemplars) {
    if (
      item &&
      typeof item.id === 'string' &&
      typeof item.classId === 'string' &&
      item.classId in HK_CLASS_MAP &&
      Array.isArray(item.embedding) &&
      item.embedding.length === 768
    ) {
      validExemplars.push({
        id: item.id,
        classId: item.classId as HkClassId,
        embedding: l2Normalize(item.embedding),
        yoloClass: item.yoloClass,
        sourceLabel: item.sourceLabel,
        createdAt: typeof item.createdAt === 'number' ? item.createdAt : Date.now(),
      })
    }
  }
  return {
    version: 1,
    bankName: data.bankName || 'Imported Team Bank',
    updatedAt: data.updatedAt || new Date().toISOString(),
    encoder: data.encoder || CURRENT_BANK_ENCODER,
    embeddingDim: data.embeddingDim || 768,
    exemplars: validExemplars,
  }
}

/**
 * Merge incoming exemplars into existing bank, skipping near-duplicates (> 0.985 cosine for same class).
 */
export function mergeFingerprintBanks(
  existing: FingerprintExemplar[],
  incoming: FingerprintExemplar[],
  dedupThreshold = 0.985,
): { merged: FingerprintExemplar[]; added: FingerprintExemplar[]; skippedCount: number } {
  const merged = [...existing]
  const added: FingerprintExemplar[] = []
  let skippedCount = 0

  for (const item of incoming) {
    const norm = l2Normalize(item.embedding)
    let isDup = false
    for (const cur of merged) {
      if (cur.classId !== item.classId) continue
      if (cosineSimilarity(cur.embedding, norm) > dedupThreshold) {
        isDup = true
        break
      }
    }
    if (isDup) {
      skippedCount++
    } else {
      const normalizedItem: FingerprintExemplar = {
        ...item,
        id: item.id || `ex_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
        embedding: norm,
      }
      merged.push(normalizedItem)
      added.push(normalizedItem)
    }
  }

  return { merged, added, skippedCount }
}

export async function fetchDefaultTeamBank(): Promise<FingerprintBankFile | null> {
  try {
    const res = await fetch('./default-bank.hkbank.json')
    if (!res.ok) return null
    const text = await res.text()
    return parseBankJson(text)
  } catch {
    return null
  }
}
