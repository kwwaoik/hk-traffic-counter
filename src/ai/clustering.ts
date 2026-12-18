import type { CountEvent, VisualCluster } from '../types/survey'
import { cosineSimilarity, l2Normalize } from './classifier'

/**
 * Group unreviewed events by embedding cosine similarity so the user can confirm
 * batches of visually similar vehicles (e.g. HK red taxis or green minibuses) in 1 click.
 */
export function clusterUnreviewedEvents(
  events: CountEvent[],
  similarityThreshold = 0.915,
  maxClusterSize = 24,
): VisualCluster[] {
  const candidates = events.filter(
    (e) => !e.deleted && !e.reviewed && e.needsReview && e.embedding && e.embedding.length > 0,
  )

  if (candidates.length === 0) return []

  // Adaptive session-mean centering across all non-deleted vehicle events to suppress
  // SigLIP2 camera/asphalt cone anisotropy without breaking small or isotropic test sets.
  const bgPool = events.filter(
    (e) => !e.deleted && e.yoloClass !== 'person' && e.embedding && e.embedding.length > 0,
  )
  let centeredMap: Map<string, number[]> | null = null
  if (bgPool.length >= 6) {
    const dim = bgPool[0].embedding!.length
    const mean = new Float64Array(dim)
    let validBgCount = 0
    for (const ev of bgPool) {
      if (ev.embedding!.length !== dim) continue
      for (let i = 0; i < dim; i++) mean[i] += ev.embedding![i]
      validBgCount++
    }
    if (validBgCount >= 6) {
      for (let i = 0; i < dim; i++) mean[i] /= validBgCount
      const meanNorm = l2Normalize(mean)
      let alignSum = 0
      for (const ev of bgPool) {
        if (ev.embedding!.length !== dim) continue
        alignSum += cosineSimilarity(ev.embedding!, meanNorm)
      }
      const avgAlign = alignSum / validBgCount
      if (avgAlign >= 0.65) {
        centeredMap = new Map()
        for (const ev of candidates) {
          if (ev.yoloClass === 'person' || ev.embedding!.length !== dim) continue
          const c = new Float64Array(dim)
          for (let i = 0; i < dim; i++) c[i] = ev.embedding![i] - mean[i]
          centeredMap.set(ev.id, l2Normalize(c))
        }
      }
    }
  }

  // Sort deterministically by confidence desc so best prototypes seed clusters
  const sorted = [...candidates].sort((a, b) => b.confidence - a.confidence)
  const assigned = new Set<string>()
  const clusters: VisualCluster[] = []

  for (const seed of sorted) {
    if (assigned.has(seed.id) || !seed.embedding) continue
    assigned.add(seed.id)
    const members: CountEvent[] = [seed]
    const seedCen = centeredMap?.get(seed.id)

    // Find all unassigned compatible events close to the seed
    for (const other of sorted) {
      if (members.length >= maxClusterSize) break
      if (assigned.has(other.id) || !other.embedding) continue
      if (seed.yoloClass === 'person' && other.yoloClass !== 'person') continue
      if (seed.yoloClass !== 'person' && other.yoloClass === 'person') continue
      if (
        (seed.yoloClass === 'truck' && other.yoloClass === 'car') ||
        (seed.yoloClass === 'car' && other.yoloClass === 'truck')
      ) {
        continue
      }

      const sim = cosineSimilarity(seed.embedding, other.embedding)
      if (sim < similarityThreshold) continue

      if (seedCen && centeredMap?.has(other.id)) {
        const cenSim = cosineSimilarity(seedCen, centeredMap.get(other.id)!)
        if (cenSim < 0.30) continue
      }

      assigned.add(other.id)
      members.push(other)
    }

    const avgConf =
      members.reduce((sum, m) => sum + m.confidence, 0) / Math.max(1, members.length)
    const medoids = selectMedoidEventIds(members, 3)

    clusters.push({
      id: `cluster_${seed.id}`,
      suggestedClass: seed.classId,
      avgConfidence: Number(avgConf.toFixed(3)),
      events: members,
      medoidIds: medoids,
    })
  }

  // Largest clusters first so user clears high-leverage batches immediately
  clusters.sort((a, b) => b.events.length - a.events.length || a.avgConfidence - b.avgConfidence)
  return clusters
}

/**
 * Pick up to `maxCount` diverse representative medoid event IDs from a confirmed batch
 * using farthest-point sampling so the Fingerprint Bank stays compact and multi-angle.
 */
export function selectMedoidEventIds(events: CountEvent[], maxCount = 3): string[] {
  const withEmb = events.filter((e) => e.embedding && e.embedding.length > 0)
  if (withEmb.length === 0) return []
  if (withEmb.length <= maxCount) return withEmb.map((e) => e.id)

  // First medoid: highest average similarity to other cluster members
  let bestIdx = 0
  let bestAvgSim = -Infinity
  for (let i = 0; i < withEmb.length; i++) {
    let sum = 0
    for (let j = 0; j < withEmb.length; j++) {
      if (i !== j) sum += cosineSimilarity(withEmb[i].embedding!, withEmb[j].embedding!)
    }
    const avg = sum / (withEmb.length - 1)
    if (avg > bestAvgSim) {
      bestAvgSim = avg
      bestIdx = i
    }
  }

  const chosen: CountEvent[] = [withEmb[bestIdx]]
  const chosenIds = new Set([withEmb[bestIdx].id])

  // Greedily pick diverse outliers inside the confirmed cluster (farthest from already chosen)
  while (chosen.length < maxCount) {
    let nextEv: CountEvent | null = null
    let lowestMaxSim = Infinity
    for (const candidate of withEmb) {
      if (chosenIds.has(candidate.id)) continue
      let maxSimToChosen = -Infinity
      for (const c of chosen) {
        const s = cosineSimilarity(candidate.embedding!, c.embedding!)
        if (s > maxSimToChosen) maxSimToChosen = s
      }
      if (maxSimToChosen < lowestMaxSim) {
        lowestMaxSim = maxSimToChosen
        nextEv = candidate
      }
    }
    if (!nextEv) break
    chosen.push(nextEv)
    chosenIds.add(nextEv.id)
  }

  return chosen.map((c) => c.id)
}
