import type { CountEvent, SurveySession } from '../types/survey'
import { HK_CLASSES, HK_VEHICLE_CLASSES, type HkClassId } from '../types/taxonomy'

export const FIFTEEN_MIN_MS = 15 * 60 * 1000

export interface TimeBinSummary {
  binIndex: number
  startMs: number
  endMs: number
  label: string // e.g. "07:30-07:45"
  counts: Record<HkClassId, number>
  totalVehicles: number
  totalPedestrians: number
  totalPcu: number
  isPeakHourByPcu: boolean
  isPeakHourByVeh: boolean
}

export interface PeakHourSummary {
  windowLabel: string
  startBinIndex: number
  endBinIndex: number
  binCount: number
  totalVehicles: number
  totalPedestrians: number
  totalPcu: number
  phfByVeh: number
  phfByPcu: number
  classTotals: Record<HkClassId, number>
}

export interface StreamSummary {
  key: string // `${lineId}::${direction}`
  lineId: string
  lineName: string
  direction: string
  directionLabel: string
  bins: TimeBinSummary[]
  totals: Record<HkClassId, number>
  totalVehicles: number
  totalPedestrians: number
  totalPcu: number
  peakByPcu: PeakHourSummary | null
  peakByVeh: PeakHourSummary | null
}

export interface SurveyAnalyticsReport {
  overall: StreamSummary
  streams: StreamSummary[]
  activeEventCount: number
  reviewedCount: number
  pendingReviewCount: number
  deletedCount: number
}

export function emptyClassCounts(): Record<HkClassId, number> {
  const rec = {} as Record<HkClassId, number>
  for (const c of HK_CLASSES) rec[c.id] = 0
  return rec
}

export function floorTo15MinLocal(ms: number): number {
  const d = new Date(ms)
  d.setSeconds(0, 0)
  d.setMinutes(Math.floor(d.getMinutes() / 15) * 15)
  return d.getTime()
}

export function formatTimeHm(ms: number): string {
  const d = new Date(ms)
  const hh = String(d.getHours()).padStart(2, '0')
  const mm = String(d.getMinutes()).padStart(2, '0')
  return `${hh}:${mm}`
}

export function formatDurationHms(sec: number): string {
  const s = Math.max(0, Math.floor(sec))
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const rem = s % 60
  if (h > 0) {
    return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`
  }
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`
}

function summarizeStream(params: {
  key: string
  lineId: string
  lineName: string
  direction: string
  directionLabel: string
  events: CountEvent[]
  firstBinMs: number
  binCount: number
  pcuFactors: Record<HkClassId, number>
}): StreamSummary {
  const { key, lineId, lineName, direction, directionLabel, events, firstBinMs, binCount, pcuFactors } = params

  const bins: TimeBinSummary[] = []
  for (let i = 0; i < binCount; i++) {
    const startMs = firstBinMs + i * FIFTEEN_MIN_MS
    const endMs = startMs + FIFTEEN_MIN_MS
    bins.push({
      binIndex: i,
      startMs,
      endMs,
      label: `${formatTimeHm(startMs)}-${formatTimeHm(endMs)}`,
      counts: emptyClassCounts(),
      totalVehicles: 0,
      totalPedestrians: 0,
      totalPcu: 0,
      isPeakHourByPcu: false,
      isPeakHourByVeh: false,
    })
  }

  const totals = emptyClassCounts()
  let totalVehicles = 0
  let totalPedestrians = 0
  let totalPcu = 0

  for (const ev of events) {
    const idx = Math.max(0, Math.min(binCount - 1, Math.floor((ev.realTimestampMs - firstBinMs) / FIFTEEN_MIN_MS)))
    const bin = bins[idx]
    if (!bin) continue
    bin.counts[ev.classId] = (bin.counts[ev.classId] || 0) + 1
    totals[ev.classId] = (totals[ev.classId] || 0) + 1
  }

  for (const bin of bins) {
    let veh = 0
    let pcu = 0
    for (const c of HK_VEHICLE_CLASSES) {
      const n = bin.counts[c.id] || 0
      veh += n
      pcu += n * (pcuFactors[c.id] ?? c.defaultPcu)
    }
    const ped = bin.counts.Ped || 0
    const pedPcu = ped * (pcuFactors.Ped ?? 0)
    bin.totalVehicles = veh
    bin.totalPedestrians = ped
    bin.totalPcu = Number((pcu + pedPcu).toFixed(2))
    totalVehicles += veh
    totalPedestrians += ped
    totalPcu += bin.totalPcu
  }
  totalPcu = Number(totalPcu.toFixed(2))

  const findPeak = (metric: 'totalPcu' | 'totalVehicles'): PeakHourSummary | null => {
    if (bins.length === 0) return null
    const winSize = Math.min(4, bins.length)
    let bestStart = 0
    let bestVal = -1
    for (let i = 0; i <= bins.length - winSize; i++) {
      let sum = 0
      for (let j = 0; j < winSize; j++) {
        sum += bins[i + j][metric]
      }
      if (sum > bestVal) {
        bestVal = sum
        bestStart = i
      }
    }

    const slice = bins.slice(bestStart, bestStart + winSize)
    const classTotals = emptyClassCounts()
    let winVeh = 0
    let winPed = 0
    let winPcu = 0
    let max15Veh = 0
    let max15Pcu = 0

    for (const b of slice) {
      if (metric === 'totalPcu') b.isPeakHourByPcu = true
      else b.isPeakHourByVeh = true
      for (const c of HK_CLASSES) {
        classTotals[c.id] += b.counts[c.id] || 0
      }
      winVeh += b.totalVehicles
      winPed += b.totalPedestrians
      winPcu += b.totalPcu
      if (b.totalVehicles > max15Veh) max15Veh = b.totalVehicles
      if (b.totalPcu > max15Pcu) max15Pcu = b.totalPcu
    }

    const phfByVeh = max15Veh > 0 ? Number((winVeh / (winSize * max15Veh)).toFixed(3)) : 0
    const phfByPcu = max15Pcu > 0 ? Number((winPcu / (winSize * max15Pcu)).toFixed(3)) : 0

    return {
      windowLabel: `${formatTimeHm(slice[0].startMs)}-${formatTimeHm(slice[slice.length - 1].endMs)}`,
      startBinIndex: bestStart,
      endBinIndex: bestStart + winSize - 1,
      binCount: winSize,
      totalVehicles: winVeh,
      totalPedestrians: winPed,
      totalPcu: Number(winPcu.toFixed(2)),
      phfByVeh,
      phfByPcu,
      classTotals,
    }
  }

  return {
    key,
    lineId,
    lineName,
    direction,
    directionLabel,
    bins,
    totals,
    totalVehicles,
    totalPedestrians,
    totalPcu,
    peakByPcu: findPeak('totalPcu'),
    peakByVeh: findPeak('totalVehicles'),
  }
}

export function buildSurveyAnalytics(
  session: SurveySession,
  events: CountEvent[],
): SurveyAnalyticsReport {
  const activeEvents = events.filter((e) => !e.deleted)
  const deletedCount = events.length - activeEvents.length
  const reviewedCount = activeEvents.filter((e) => e.reviewed || e.source === 'manual').length
  const pendingReviewCount = activeEvents.filter((e) => e.needsReview && !e.reviewed).length

  const totalClipDurationSec = session.clips.reduce((acc, c) => acc + c.durationSec, 0)
  const minEventMs = activeEvents.reduce(
    (m, e) => Math.min(m, e.realTimestampMs),
    session.startTimeMs,
  )
  const maxEventMs = activeEvents.reduce(
    (m, e) => Math.max(m, e.realTimestampMs),
    session.startTimeMs + Math.max(1, totalClipDurationSec) * 1000,
  )

  const firstBinMs = floorTo15MinLocal(minEventMs)
  const lastBinStartMs = floorTo15MinLocal(Math.max(firstBinMs, maxEventMs - 1))
  const binCount = Math.max(1, Math.floor((lastBinStartMs - firstBinMs) / FIFTEEN_MIN_MS) + 1)

  const overall = summarizeStream({
    key: 'ALL',
    lineId: 'ALL',
    lineName: '全部偵測線合計',
    direction: 'ALL',
    directionLabel: 'All Directions',
    events: activeEvents,
    firstBinMs,
    binCount,
    pcuFactors: session.pcuFactors,
  })

  // Group into individual Line + Direction streams
  const streamGroups = new Map<
    string,
    { lineId: string; lineName: string; direction: string; directionLabel: string; events: CountEvent[] }
  >()
  for (const ev of activeEvents) {
    const key = `${ev.lineId}::${ev.direction}`
    let g = streamGroups.get(key)
    if (!g) {
      g = {
        lineId: ev.lineId,
        lineName: ev.lineName,
        direction: ev.direction,
        directionLabel: ev.directionLabel,
        events: [],
      }
      streamGroups.set(key, g)
    }
    g.events.push(ev)
  }

  const streams: StreamSummary[] = []
  for (const [key, g] of streamGroups.entries()) {
    streams.push(
      summarizeStream({
        key,
        lineId: g.lineId,
        lineName: g.lineName,
        direction: g.direction,
        directionLabel: g.directionLabel,
        events: g.events,
        firstBinMs,
        binCount,
        pcuFactors: session.pcuFactors,
      }),
    )
  }

  return {
    overall,
    streams,
    activeEventCount: activeEvents.length,
    reviewedCount,
    pendingReviewCount,
    deletedCount,
  }
}
