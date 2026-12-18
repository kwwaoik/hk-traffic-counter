import assert from 'node:assert/strict'
import ExcelJS from 'exceljs'
import { ByteTracker, applyClassAgnosticNms } from '../src/ai/bytetrack.ts'
import {
  classifyWithHybridEngine,
  cosineSimilarity,
  l2Normalize,
  reclassifyUnreviewedEvents,
} from '../src/ai/classifier.ts'
import { clusterUnreviewedEvents, selectMedoidEventIds } from '../src/ai/clustering.ts'
import { checkLineCrossing } from '../src/ai/geometry.ts'
import {
  CameraStabilizer,
  STAB_H,
  STAB_W,
  computeEdgeMapFromRgba,
} from '../src/ai/stabilizer.ts'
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
  const plbTwin1 = l2Normalize(plbSeed.map((v, idx) => v + (idx % 2 === 0 ? 0.005 : -0.005)))
  const plbTwin2 = l2Normalize(plbSeed.map((v, idx) => v + (idx % 3 === 0 ? 0.007 : -0.005)))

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

  const clusters = clusterUnreviewedEvents(unreviewedEvents)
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
  assert.equal(rescore.updatedEvents[0].bankAssisted, true)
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

  const legacyBankJson = JSON.stringify({
    version: 1,
    bankName: 'Legacy Patch16',
    updatedAt: '2026-01-01T00:00:00Z',
    encoder: 'siglip2-base-patch16-224',
    embeddingDim: 768,
    exemplars: bank,
  })
  assert.throws(() => parseBankJson(legacyBankJson), /不相容/)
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
    sampleFps: 5,
    yoloVariant: 'yolov10n',
    confidenceThreshold: 0.62,
    yoloConfThreshold: 0.28,
    stabilizeCamera: true,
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

  console.log('5. Testing CameraStabilizer with +10,-6 px shake + center bus occlusion + parked car...')
  function buildStreetRgba(shiftX: number, shiftY: number, busBox?: { x1: number; y1: number; x2: number; y2: number }) {
    const rgba = new Uint8ClampedArray(STAB_W * STAB_H * 4)
    for (let y = 0; y < STAB_H; y++) {
      for (let x = 0; x < STAB_W; x++) {
        const wx = x - shiftX
        const wy = y - shiftY
        // Rich deterministic architectural/road-marking texture across whole frame
        const stripe = ((Math.floor(wx / 7) + Math.floor(wy / 6)) % 2 === 0 ? 70 : 185)
        const curb = Math.abs((wx * 3 + wy * 2) % 19) < 4 ? 240 : stripe
        const p = (y * STAB_W + x) * 4
        rgba[p] = curb
        rgba[p + 1] = curb
        rgba[p + 2] = curb
        rgba[p + 3] = 255
      }
    }
    if (busBox) {
      const bx1 = Math.max(0, Math.floor(busBox.x1 * STAB_W))
      const by1 = Math.max(0, Math.floor(busBox.y1 * STAB_H))
      const bx2 = Math.min(STAB_W, Math.ceil(busBox.x2 * STAB_W))
      const by2 = Math.min(STAB_H, Math.ceil(busBox.y2 * STAB_H))
      for (let y = by1; y < by2; y++) {
        for (let x = bx1; x < bx2; x++) {
          const p = (y * STAB_W + x) * 4
          const v = (x + y) % 8 < 4 ? 220 : 30
          rgba[p] = v
          rgba[p + 1] = 40
          rgba[p + 2] = 40
        }
      }
    }
    return rgba
  }

  const stabilizer = new CameraStabilizer()
  const refEdge = computeEdgeMapFromRgba(buildStreetRgba(0, 0))
  const off0 = stabilizer.estimateFromEdgeMap(refEdge, [])
  assert.equal(off0.dx, 0)
  assert.equal(off0.dy, 0)

  // Shake by (+10, -6) pixels while a huge moving bus covers middle of road!
  const busBox = { x1: 0.32, y1: 0.25, x2: 0.68, y2: 0.78 }
  const shakenEdge = computeEdgeMapFromRgba(buildStreetRgba(10, -6, busBox))
  const off1 = stabilizer.estimateFromEdgeMap(shakenEdge, [busBox])
  const recoveredPxX = off1.dx * STAB_W
  const recoveredPxY = off1.dy * STAB_H
  assert.ok(Math.abs(recoveredPxX - 10) <= 1.5, `Expected dx ~10px, got ${recoveredPxX}`)
  assert.ok(Math.abs(recoveredPxY - -6) <= 1.5, `Expected dy ~-6px, got ${recoveredPxY}`)

  // Parked car sitting right above y=0.50 line (bottom y2=0.49 in ref coords)
  // Without stabilization, a -6px (-0.067) vertical shake could shift detections across line;
  // WITH stabilization (-offset), its stabilized anchor stays pinned at 0.49 => 0 false crossings!
  const parkedTracker = new ByteTracker()
  let falseCrossings = 0
  for (const [sx, sy] of [
    [0, 0],
    [10, -6],
    [-8, 5],
    [0, 0],
  ] as const) {
    const curEdge = computeEdgeMapFromRgba(buildStreetRgba(sx, sy, busBox))
    const curOff = stabilizer.estimateFromEdgeMap(curEdge, [busBox])
    const rawParkedBox = {
      x1: 0.1 + curOff.dx,
      y1: 0.39 + curOff.dy,
      x2: 0.2 + curOff.dx,
      y2: 0.49 + curOff.dy,
    }
    const stabParkedBox = {
      x1: rawParkedBox.x1 - curOff.dx,
      y1: rawParkedBox.y1 - curOff.dy,
      x2: rawParkedBox.x2 - curOff.dx,
      y2: rawParkedBox.y2 - curOff.dy,
    }
    const { activeTracks } = parkedTracker.update([
      { bbox: stabParkedBox, yoloClass: 'car', score: 0.95 },
    ])
    for (const t of activeTracks) {
      if (t.hits >= 2 && checkLineCrossing(t.prevAnchor, t.currAnchor, line)) {
        falseCrossings++
      }
    }
  }
  assert.equal(falseCrossings, 0, 'Parked car near line must have 0 false crossings under shake')
  console.log(`   OK! Shake recovered: (${recoveredPxX.toFixed(2)}px, ${recoveredPxY.toFixed(2)}px), false crossings: 0`)

  console.log('6. Testing class-agnostic NMS on overlapping YOLO dual detections...')
  const nmsKept = applyClassAgnosticNms([
    { bbox: { x1: 0.35, y1: 0.4, x2: 0.45, y2: 0.56 }, yoloClass: 'bus', score: 0.61 },
    { bbox: { x1: 0.352, y1: 0.402, x2: 0.448, y2: 0.558 }, yoloClass: 'car', score: 0.60 },
    { bbox: { x1: 0.72, y1: 0.45, x2: 0.75, y2: 0.55 }, yoloClass: 'person', score: 0.75 },
  ])
  assert.equal(nmsKept.length, 2, 'Overlapping car+bus on same vehicle must collapse to 1 detection')
  assert.equal(nmsKept[0].yoloClass, 'person')
  assert.equal(nmsKept[1].yoloClass, 'bus')
  console.log('   OK!')

  console.log('7. Testing perspective-scaled ByteTracker prevents opposite-lane track hijacking...')
  const roadLine: DetectionLine = {
    id: 'road_l',
    name: 'Road',
    p1: { x: 0.25, y: 0.62 },
    p2: { x: 0.78, y: 0.62 },
    dirABLabel: 'Southbound',
    dirBALabel: 'Northbound',
    filter: 'vehicles',
    color: '#1D4ED8',
    enabled: true,
  }
  const laneTracker = new ByteTracker({ highThresh: 0.28, lowThresh: 0.15, maxLostFrames: 8 })
  const laneEvents: Array<{ trackId: number; dir: string }> = []
  const nbYs = [0.66, 0.60, 0.53, 0.45, 0.37, 0.29]
  const sbYs = [0.29, 0.36, 0.44, 0.53, 0.61, 0.70]
  const simFrames = [
    ...nbYs.map((y2) => [{ bbox: { x1: 0.455, y1: y2 - 0.06, x2: 0.485, y2 }, yoloClass: 'car' as const, score: 0.75 }]),
    [],
    ...sbYs.map((y2) => [{ bbox: { x1: 0.525, y1: y2 - 0.065, x2: 0.555, y2 }, yoloClass: 'bus' as const, score: 0.85 }]),
  ]
  for (const frameDets of simFrames) {
    const { activeTracks } = laneTracker.update(frameDets)
    for (const tr of activeTracks) {
      if (tr.hits < 2 || tr.countedLines.has(roadLine.id)) continue
      const dir = checkLineCrossing(tr.prevAnchor, tr.currAnchor, roadLine)
      if (dir) {
        tr.countedLines.add(roadLine.id)
        laneEvents.push({ trackId: tr.trackId, dir })
      }
    }
  }
  assert.equal(laneEvents.length, 2, `Expected 2 crossings (BA then AB), got ${JSON.stringify(laneEvents)}`)
  assert.equal(laneEvents[0].dir, 'BA')
  assert.equal(laneEvents[1].dir, 'AB')
  assert.notEqual(laneEvents[0].trackId, laneEvents[1].trackId, 'Oncoming SB vehicle must spawn fresh trackId')
  console.log('   OK!')

  console.log('8. Testing bus-tagged HK Red Taxi is not killed by heavy prior penalty...')
  const taxiProbe = l2Normalize(textEmbeddingsJson.classes.Taxi.embeddings[0])
  const taxiAsBus = classifyWithHybridEngine({
    embedding: taxiProbe,
    yoloClass: 'bus',
    yoloConfidence: 0.75,
    bbox: { x1: 0.38, y1: 0.5, x2: 0.48, y2: 0.65 },
    bank: [],
    confidenceThreshold: 0.62,
  })
  assert.equal(taxiAsBus.classId, 'Taxi', `Expected Taxi even with yolo=bus, got ${taxiAsBus.classId}`)
  console.log('   OK!')

  console.log('9. Testing single-class PC bank does NOT hijack trucks or unrelated anisotropic vehicles...')
  const textBasis: number[][] = []
  for (const info of Object.values(textEmbeddingsJson.classes)) {
    for (const emb of info.embeddings) {
      const v = [...emb]
      for (const b of textBasis) {
        const dot = cosineSimilarity(v, b)
        for (let i = 0; i < v.length; i++) v[i] -= dot * b[i]
      }
      let normSq = 0
      for (let i = 0; i < v.length; i++) normSq += v[i] * v[i]
      if (normSq > 1e-6) textBasis.push(l2Normalize(v))
    }
  }
  const makeOrthogonalBasis = (dim: number, count: number): number[][] => {
    const basis: number[][] = []
    for (let k = 0; k < count; k++) {
      const vec = new Array<number>(dim)
      for (let i = 0; i < dim; i++) {
        vec[i] = Math.cos((i + 1) * (k + 1) * 0.173)
      }
      for (const b of textBasis) {
        const dot = cosineSimilarity(vec, b)
        for (let i = 0; i < dim; i++) vec[i] -= dot * b[i]
      }
      for (const b of basis) {
        const dot = cosineSimilarity(vec, b)
        for (let i = 0; i < dim; i++) vec[i] -= dot * b[i]
      }
      basis.push(l2Normalize(vec))
    }
    return basis
  }
  const [cone, o0, o1, o2, o3, o4, o5] = makeOrthogonalBasis(768, 7)
  const makeConeVec = (ortho: number[], extra?: number[], extraScale = 0) =>
    l2Normalize(cone.map((c, i) => c * 0.922 + ortho[i] * 0.387 + (extra ? extra[i] * extraScale : 0)))

  const taxiProbe9 = l2Normalize(textEmbeddingsJson.classes.Taxi.embeddings[0])
  const dbProbe9 = l2Normalize(textEmbeddingsJson.classes.DB.embeddings[0])
  const pcCarVec = makeConeVec(o0)
  const greenTruckVec = makeConeVec(o1)
  const redTaxiVec = makeConeVec(o2, taxiProbe9, 0.01)
  const doubleDeckerVec = makeConeVec(o3, dbProbe9, 0.01)
  assert.ok(Math.abs(cosineSimilarity(pcCarVec, greenTruckVec) - 0.85) < 0.01)

  const makeTestEvent = (
    id: string,
    yoloClass: 'car' | 'truck' | 'bus',
    classId: 'PC' | 'MGV' | 'Taxi' | 'DB' | 'LGV',
    emb: number[],
  ): CountEvent => ({
    id,
    sessionId: 's_aniso',
    clipIndex: 0,
    clipTimeSec: 15,
    stitchedTimeSec: 15,
    realTimestampMs: 1700000015000,
    lineId: 'whole_frame',
    lineName: 'Whole Frame',
    direction: 'WHOLE',
    directionLabel: '全畫面',
    trackId: Number(id.replace(/\D/g, '')) || 1,
    classId,
    yoloClass,
    yoloConfidence: 0.82,
    confidence: 0.42,
    margin: 0.04,
    embedding: emb,
    needsReview: true,
    reviewed: false,
    deleted: false,
    source: 'ai',
    bbox: { x1: 0.25, y1: 0.35, x2: 0.45, y2: 0.6 },
    createdAt: Date.now(),
  })

  const singlePcBank: FingerprintExemplar[] = [
    { id: 'ex_pc_1', classId: 'PC', embedding: pcCarVec, yoloClass: 'car', createdAt: Date.now() },
  ]
  const unrelatedEvents = [
    makeTestEvent('t9_truck_1', 'truck', 'MGV', greenTruckVec),
    makeTestEvent('t9_taxi_2', 'car', 'Taxi', redTaxiVec),
    makeTestEvent('t9_bus_3', 'bus', 'DB', doubleDeckerVec),
  ]
  const afterPcConfirm = reclassifyUnreviewedEvents(unrelatedEvents, singlePcBank, 0.62)
  for (const ev of afterPcConfirm.updatedEvents) {
    assert.notEqual(ev.classId, 'PC', `${ev.id} (${ev.yoloClass}) must NOT be hijacked to PC by 1-class bank`)
    assert.equal(ev.needsReview, true, `${ev.id} must remain in review queue instead of disappearing`)
  }

  // Adversarial high visual similarity (~0.935) to a PC exemplar must still NOT hijack a YOLO truck
  const truckNearPc = l2Normalize(pcCarVec.map((v, i) => v + o4[i] * 0.38))
  assert.ok(cosineSimilarity(truckNearPc, pcCarVec) >= 0.93)
  const truckCheck = classifyWithHybridEngine({
    embedding: truckNearPc,
    yoloClass: 'truck',
    yoloConfidence: 0.78,
    bbox: { x1: 0.25, y1: 0.35, x2: 0.45, y2: 0.6 },
    bank: singlePcBank,
    confidenceThreshold: 0.62,
  })
  assert.notEqual(truckCheck.classId, 'PC', 'YOLO truck must not be hijacked by PC exemplar even at 0.93 sim')
  assert.equal(truckCheck.bankAssisted, false)
  console.log('   OK!')

  console.log('10. Testing anisotropic clustering groups true twins without merging cross-class road cars...')
  const pcTwinVec = makeConeVec(o0, o5, 0.08)
  assert.ok(cosineSimilarity(pcCarVec, pcTwinVec) >= 0.95)
  const anisoPool: CountEvent[] = [
    makeTestEvent('c10_1', 'car', 'PC', pcCarVec),
    makeTestEvent('c10_2', 'car', 'PC', pcTwinVec),
    makeTestEvent('c10_3', 'truck', 'MGV', greenTruckVec),
    makeTestEvent('c10_4', 'car', 'Taxi', redTaxiVec),
    makeTestEvent('c10_5', 'bus', 'DB', doubleDeckerVec),
    makeTestEvent('c10_6', 'bus', 'LGV', makeConeVec(o4)),
  ]
  const anisoClusters = clusterUnreviewedEvents(anisoPool)
  assert.equal(anisoClusters.length, 5, `Expected 5 clusters (1 twin pair + 4 singletons), got ${anisoClusters.length}`)
  assert.equal(anisoClusters[0].events.length, 2)
  assert.deepEqual(
    anisoClusters[0].events.map((e) => e.id).sort(),
    ['c10_1', 'c10_2'],
  )
  console.log('   OK!')

  console.log('11. Testing bank reset restores bank-assisted events to zero-shot state...')
  const resetRescore = reclassifyUnreviewedEvents(rescore.updatedEvents, [], 0.62, true)
  assert.equal(resetRescore.updatedEvents[0].needsReview, true)
  assert.equal(resetRescore.updatedEvents[0].bankAssisted, false)
  console.log('   OK!')

  console.log('\n[test-core] ALL CORE TESTS PASSED!')
}

main().catch((err) => {
  console.error('[test-core] FAILED:', err)
  process.exit(1)
})
