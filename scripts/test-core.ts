import assert from 'node:assert/strict'
import ExcelJS from 'exceljs'
import { ByteTracker } from '../src/ai/bytetrack.ts'
import {
  classifyWithHybridEngine,
  l2Normalize,
  reclassifyUnreviewedEvents,
} from '../src/ai/classifier.ts'
import { clusterUnreviewedEvents, selectMedoidEventIds } from '../src/ai/clustering.ts'
import { checkLineCrossing } from '../src/ai/geometry.ts'
import textEmbeddingsJson from '../src/data/hkTextEmbeddings.json'
import type { CountEvent, DetectionLine, FingerprintExemplar, SurveySession } from '../src/types/survey.ts'
import { DEFAULT_PCU_FACTORS } from '../src/types/taxonomy.ts'
import { buildSurveyAnalytics } from '../src/utils/analytics.ts'
import { mergeFingerprintBanks, parseBankJson, serializeBankJson } from '../src/utils/bankIO.ts'
import { exportSurveyExcelBytes } from '../src/utils/excelExport.ts'

async function main() {
  console.log('1. Testing ByteTracker & line crossing direction...')
  const line: DetectionLine = {
    id: 'l1',
    name: 'Test NB',
    p1: { x: 0.2, y: 0.5 },
    p2: { x: 0.8, y: 0.5 },
    dirABLabel: 'Northbound',
    dirBALabel: 'Southbound',
    filter: 'all',
    color: '#1D4ED8',
    enabled: true,
  }
  const tracker = new ByteTracker()
  // Car moves top-to-bottom across y=0.5 (AB direction since p1->p2 is +x, +y is cross > 0)
  const ys = [0.25, 0.35, 0.45, 0.55, 0.65]
  let crossings = 0
  let crossedDir: string | null = null
  const counted = new Set<string>()
  for (const yc of ys) {
    const { activeTracks } = tracker.update([
      {
        bbox: { x1: 0.4, y1: yc - 0.1, x2: 0.5, y2: yc },
        yoloClass: 'car',
        score: 0.9,
      },
    ])
    assert.equal(activeTracks.length, 1)
    assert.equal(activeTracks[0].trackId, 1, 'Track ID must stay stable')
    const t = activeTracks[0]
    if (t.hits >= 2 && !counted.has('l1')) {
      const dir = checkLineCrossing(t.prevAnchor, t.currAnchor, line)
      if (dir) {
        crossings++
        crossedDir = dir
        counted.add('l1')
      }
    }
  }
  assert.equal(crossings, 1)
  assert.equal(crossedDir, 'AB')

  // Reverse movement (BA)
  const dirRev = checkLineCrossing({ x: 0.5, y: 0.56 }, { x: 0.5, y: 0.44 }, line)
  assert.equal(dirRev, 'BA')
  // Non-crossing jitter stays null
  const dirSameSide = checkLineCrossing({ x: 0.5, y: 0.44 }, { x: 0.5, y: 0.48 }, line)
  assert.equal(dirSameSide, null)
  console.log('   OK!')

  console.log('2. Testing Hybrid Classifier + Clustering + Live Re-scoring...')
  const plbSeed = l2Normalize(
    textEmbeddingsJson.classes.PLB.embeddings[0].map((v, idx) => v * 0.4 + Math.sin(idx) * 0.6),
  )
  const plbTwin1 = l2Normalize(plbSeed.map((v, idx) => v + (idx % 2 === 0 ? 0.01 : -0.01)))
  const plbTwin2 = l2Normalize(plbSeed.map((v, idx) => v + (idx % 3 === 0 ? 0.015 : -0.01)))

  const unreviewedEvents: CountEvent[] = [
    {
      id: 'u1',
      sessionId: 's1',
      clipIndex: 0,
      clipTimeSec: 10,
      stitchedTimeSec: 10,
      realTimestampMs: 1700000000000,
      lineId: 'l1',
      lineName: 'Test NB',
      direction: 'AB',
      directionLabel: 'Northbound',
      trackId: 10,
      classId: 'LGV',
      yoloClass: 'bus',
      yoloConfidence: 0.85,
      confidence: 0.45,
      margin: 0.03,
      embedding: plbTwin1,
      needsReview: true,
      reviewed: false,
      deleted: false,
      source: 'ai',
      bbox: { x1: 0.2, y1: 0.2, x2: 0.4, y2: 0.4 },
      createdAt: Date.now(),
    },
    {
      id: 'u2',
      sessionId: 's1',
      clipIndex: 0,
      clipTimeSec: 20,
      stitchedTimeSec: 20,
      realTimestampMs: 1700000010000,
      lineId: 'l1',
      lineName: 'Test NB',
      direction: 'AB',
      directionLabel: 'Northbound',
      trackId: 11,
      classId: 'LGV',
      yoloClass: 'bus',
      yoloConfidence: 0.82,
      confidence: 0.46,
      margin: 0.02,
      embedding: plbTwin2,
      needsReview: true,
      reviewed: false,
      deleted: false,
      source: 'ai',
      bbox: { x1: 0.2, y1: 0.2, x2: 0.4, y2: 0.4 },
      createdAt: Date.now(),
    },
  ]

  const clusters = clusterUnreviewedEvents(unreviewedEvents, 0.8)
  assert.equal(clusters.length, 1)
  assert.equal(clusters[0].events.length, 2)
  assert.ok(selectMedoidEventIds(clusters[0].events, 2).length === 2)

  // Confirm u1 as PLB into Fingerprint Bank, then live re-score u2!
  const bank: FingerprintExemplar[] = [
    {
      id: 'ex1',
      classId: 'PLB',
      embedding: plbTwin1,
      yoloClass: 'bus',
      createdAt: Date.now(),
    },
  ]
  const rescore = reclassifyUnreviewedEvents(unreviewedEvents.slice(1), bank, 0.62)
  assert.equal(rescore.updatedEvents[0].classId, 'PLB')
  assert.equal(rescore.updatedEvents[0].needsReview, false)
  assert.equal(rescore.newlyConfirmedCount, 1)

  const direct = classifyWithHybridEngine({
    embedding: plbTwin2,
    yoloClass: 'bus',
    yoloConfidence: 0.88,
    bbox: { x1: 0.2, y1: 0.2, x2: 0.4, y2: 0.4 },
    bank,
    confidenceThreshold: 0.62,
  })
  assert.equal(direct.classId, 'PLB')
  assert.ok(direct.confidence >= 0.85)
  console.log('   OK!')

  console.log('3. Testing zero-photo .hkbank.json export/import & dedup...')
  const bankJson = serializeBankJson(bank, 'Test Team Bank')
  assert.ok(!bankJson.includes('data:image') && !bankJson.includes('blob'), 'Must not contain image data')
  const parsed = parseBankJson(bankJson)
  assert.equal(parsed.exemplars.length, 1)
  const mergedDup = mergeFingerprintBanks(bank, parsed.exemplars)
  assert.equal(mergedDup.added.length, 0)
  assert.equal(mergedDup.skippedCount, 1)
  console.log('   OK!')

  console.log('4. Testing 15-min analytics, Peak Hour, PHF, PCU & ExcelJS workbook...')
  const baseMs = new Date(2026, 11, 17, 7, 30, 0, 0).getTime()
  const session: SurveySession = {
    id: 'test_sess',
    name: 'Test Survey',
    location: 'Nathan Rd',
    surveyor: 'Tester',
    startTimeMs: baseMs,
    clips: [
      { id: 'c1', name: 'c1.mp4', sizeBytes: 1000, durationSec: 3600, width: 1280, height: 720, offsetSec: 0, lastModified: baseMs },
      { id: 'c2', name: 'c2.mp4', sizeBytes: 1000, durationSec: 3600, width: 1280, height: 720, offsetSec: 3600, lastModified: baseMs + 3600_000 },
    ],
    lines: [line],
    wholeFrameFallback: false,
    sampleFps: 8,
    yoloVariant: 'yolov10n',
    confidenceThreshold: 0.62,
    yoloConfThreshold: 0.28,
    pcuFactors: { ...DEFAULT_PCU_FACTORS },
    status: 'completed',
    createdAt: baseMs,
    updatedAt: baseMs,
  }

  // Create 8 bins: peak in bins 3,4,5,6 (08:15-09:15) with Double-Decker Buses (PCU=2.0)
  const countsPerBin = [2, 3, 4, 10, 12, 10, 8, 2]
  const evs: CountEvent[] = []
  let eid = 1
  countsPerBin.forEach((n, binIdx) => {
    for (let i = 0; i < n; i++) {
      evs.push({
        id: `e_${eid++}`,
        sessionId: session.id,
        clipIndex: binIdx >= 4 ? 1 : 0,
        clipTimeSec: (binIdx % 4) * 900 + i * 10,
        stitchedTimeSec: binIdx * 900 + i * 10,
        realTimestampMs: baseMs + (binIdx * 900 + i * 10) * 1000,
        lineId: 'l1',
        lineName: 'Test NB',
        direction: 'AB',
        directionLabel: 'Northbound',
        trackId: eid,
        classId: i % 2 === 0 ? 'DB' : 'PC', // avg PCU = 1.5
        yoloClass: i % 2 === 0 ? 'bus' : 'car',
        yoloConfidence: 0.9,
        confidence: 0.9,
        margin: 0.5,
        needsReview: false,
        reviewed: true,
        deleted: false,
        source: 'ai',
        bbox: { x1: 0.1, y1: 0.1, x2: 0.3, y2: 0.3 },
        createdAt: baseMs,
      })
    }
  })

  const report = buildSurveyAnalytics(session, evs)
  assert.equal(report.overall.bins.length, 8)
  assert.equal(report.overall.peakByPcu?.windowLabel, '08:15-09:15')
  assert.equal(report.overall.peakByPcu?.totalVehicles, 40)
  assert.equal(report.overall.peakByPcu?.totalPcu, 60) // 20 DB (40 PCU) + 20 PC (20 PCU)
  assert.ok(report.overall.peakByPcu && report.overall.peakByPcu.phfByVeh > 0.8 && report.overall.peakByPcu.phfByVeh <= 1)

  const xlsxBytes = await exportSurveyExcelBytes(session, evs, 'bilingual')
  assert.ok(xlsxBytes.byteLength > 3000)
  const wbRead = new ExcelJS.Workbook()
  await wbRead.xlsx.load(xlsxBytes.buffer as ArrayBuffer)
  assert.ok(wbRead.getWorksheet('Summary & Peak Hour'))
  assert.ok(wbRead.getWorksheet('Overall 15-min'))
  assert.ok(wbRead.getWorksheet('Event Log'))
  console.log('   OK! Excel sheets:', wbRead.worksheets.map((w) => w.name))

  console.log('\n[test-core] ALL CORE TESTS PASSED!')
}

main().catch((err) => {
  console.error('[test-core] FAILED:', err)
  process.exit(1)
})
