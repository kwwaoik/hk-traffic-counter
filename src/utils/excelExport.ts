import ExcelJS from 'exceljs'
import type { CountEvent, SurveySession } from '../types/survey'
import { HK_CLASSES, HK_VEHICLE_CLASSES, formatClassLabel } from '../types/taxonomy'
import { buildSurveyAnalytics, formatDurationHms, type StreamSummary } from './analytics'

export type ExcelLangMode = 'bilingual' | 'en'

function sanitizeSheetName(raw: string, used: Set<string>): string {
  const cleaned = raw.replace(/[\\/?*[\]:]/g, ' ').trim().slice(0, 28) || 'Stream'
  let candidate = cleaned
  let idx = 2
  while (used.has(candidate)) {
    candidate = `${cleaned.slice(0, 25)}_${idx++}`
  }
  used.add(candidate)
  return candidate
}

function styleHeaderRow(row: ExcelJS.Row) {
  row.font = { bold: true, color: { argb: 'FFFFFFFF' }, size: 10 }
  row.fill = {
    type: 'pattern',
    pattern: 'solid',
    fgColor: { argb: 'FF1B365D' },
  }
  row.alignment = { vertical: 'middle', horizontal: 'center', wrapText: true }
  row.height = 28
}

function populateStreamSheet(
  ws: ExcelJS.Worksheet,
  stream: StreamSummary,
  session: SurveySession,
  langMode: ExcelLangMode,
) {
  ws.views = [{ state: 'frozen', ySplit: 4 }]

  ws.mergeCells('A1:O1')
  ws.getCell('A1').value = `${session.name} — ${stream.lineName} (${stream.directionLabel})`
  ws.getCell('A1').font = { bold: true, size: 13, color: { argb: 'FF1B365D' } }

  ws.mergeCells('A2:O2')
  ws.getCell('A2').value = `Location: ${session.location || '-'} | Surveyor: ${session.surveyor || '-'} | Peak Hour (PCU): ${stream.peakByPcu?.windowLabel || '-'}`
  ws.getCell('A2').font = { size: 10, color: { argb: 'FF475569' } }

  const timeHeader = langMode === 'bilingual' ? '時段 Time (15-min)' : 'Time (15-min)'
  const vehHeaders = HK_VEHICLE_CLASSES.map((c) => formatClassLabel(c.id, langMode))
  const totalVehHeader = langMode === 'bilingual' ? '總車次 Total Veh' : 'Total Veh'
  const totalPcuHeader = langMode === 'bilingual' ? '私家車當量 PCU' : 'Total PCU'
  const pedHeader = formatClassLabel('Ped', langMode)
  const peakNoteHeader = langMode === 'bilingual' ? '高峰小時 Peak' : 'Peak'

  const headerRow = ws.addRow([
    timeHeader,
    ...vehHeaders,
    totalVehHeader,
    totalPcuHeader,
    pedHeader,
    peakNoteHeader,
  ])
  ws.spliceRows(4, 0, []) // Ensure header sits cleanly on row 4
  ws.getRow(4).values = headerRow.values
  ws.spliceRows(5, 1)
  styleHeaderRow(ws.getRow(4))

  for (const b of stream.bins) {
    const row = ws.addRow([
      b.label,
      ...HK_VEHICLE_CLASSES.map((c) => b.counts[c.id] || 0),
      b.totalVehicles,
      b.totalPcu,
      b.totalPedestrians,
      b.isPeakHourByPcu ? 'PEAK HR' : '',
    ])
    row.eachCell((cell, colNum) => {
      cell.border = {
        top: { style: 'thin', color: { argb: 'FFE2E6EE' } },
        bottom: { style: 'thin', color: { argb: 'FFE2E6EE' } },
        left: { style: 'thin', color: { argb: 'FFE2E6EE' } },
        right: { style: 'thin', color: { argb: 'FFE2E6EE' } },
      }
      if (colNum > 1 && colNum < 15) {
        cell.alignment = { horizontal: 'right', vertical: 'middle' }
      } else {
        cell.alignment = { horizontal: 'center', vertical: 'middle' }
      }
      if (b.isPeakHourByPcu) {
        cell.fill = {
          type: 'pattern',
          pattern: 'solid',
          fgColor: { argb: 'FFFEF3C7' },
        }
      }
    })
  }

  // Total Row
  const totalRow = ws.addRow([
    langMode === 'bilingual' ? '全段合計 Total' : 'Total',
    ...HK_VEHICLE_CLASSES.map((c) => stream.totals[c.id] || 0),
    stream.totalVehicles,
    stream.totalPcu,
    stream.totalPedestrians,
    '',
  ])
  totalRow.font = { bold: true, color: { argb: 'FF141923' } }
  totalRow.eachCell((cell) => {
    cell.fill = { type: 'pattern', pattern: 'solid', fgColor: { argb: 'FFF1F5F9' } }
    cell.border = {
      top: { style: 'medium', color: { argb: 'FF1B365D' } },
      bottom: { style: 'double', color: { argb: 'FF1B365D' } },
    }
  })

  // Peak Hour Summary Row
  if (stream.peakByPcu) {
    const p = stream.peakByPcu
    const peakRow = ws.addRow([
      langMode === 'bilingual'
        ? `高峰小時合計 (${p.windowLabel})`
        : `Peak Hour (${p.windowLabel})`,
      ...HK_VEHICLE_CLASSES.map((c) => p.classTotals[c.id] || 0),
      p.totalVehicles,
      p.totalPcu,
      p.totalPedestrians,
      `PHF=${p.phfByPcu}`,
    ])
    peakRow.font = { bold: true, color: { argb: 'FF92400E' } }
    peakRow.eachCell((cell) => {
      cell.fill = { type: 'pattern', pattern: 'solid', fgColor: { argb: 'FFFDE68A' } }
      cell.border = {
        top: { style: 'thin', color: { argb: 'FFD97706' } },
        bottom: { style: 'medium', color: { argb: 'FFD97706' } },
      }
    })
  }

  ws.columns.forEach((col, i) => {
    col.width = i === 0 ? 24 : i >= 12 ? 15 : 13
  })
}

export async function generateSurveyWorkbook(
  session: SurveySession,
  events: CountEvent[],
  langMode: ExcelLangMode,
): Promise<ExcelJS.Workbook> {
  const report = buildSurveyAnalytics(session, events)
  const wb = new ExcelJS.Workbook()
  wb.creator = 'HK Traffic Vision'
  wb.created = new Date()

  const usedNames = new Set<string>(['Summary & Peak Hour', 'Event Log'])

  // 1. Summary & Peak Hour Sheet
  const summarySheet = wb.addWorksheet('Summary & Peak Hour')
  summarySheet.views = [{ state: 'frozen', ySplit: 6 }]
  summarySheet.mergeCells('A1:G1')
  summarySheet.getCell('A1').value =
    langMode === 'bilingual'
      ? `${session.name} — 交通流量調查總結報告 (HK Traffic Vision)`
      : `${session.name} — Traffic Survey Summary Report`
  summarySheet.getCell('A1').font = { bold: true, size: 14, color: { argb: 'FF1B365D' } }

  summarySheet.addRow([
    langMode === 'bilingual' ? '調查地點 Location' : 'Location',
    session.location || '-',
    langMode === 'bilingual' ? '調查員 Surveyor' : 'Surveyor',
    session.surveyor || '-',
    langMode === 'bilingual' ? '開拍時間 Start' : 'Start Time',
    new Date(session.startTimeMs).toLocaleString(),
  ])
  summarySheet.addRow([
    langMode === 'bilingual' ? '整體高峰 1 小時 (按 PCU)' : 'Overall Peak Hour (PCU)',
    report.overall.peakByPcu?.windowLabel || '-',
    langMode === 'bilingual' ? '高峰車次 Peak Veh' : 'Peak Hour Veh',
    report.overall.peakByPcu?.totalVehicles ?? 0,
    langMode === 'bilingual' ? '高峰當量 Peak PCU' : 'Peak Hour PCU',
    report.overall.peakByPcu?.totalPcu ?? 0,
    `PHF=${report.overall.peakByPcu?.phfByPcu ?? 0}`,
  ])
  summarySheet.addRow([
    langMode === 'bilingual' ? 'PCU 換算係數 PCU Factors' : 'PCU Factors',
    ...HK_CLASSES.filter((c) => c.isVehicle).map(
      (c) => `${c.code}:${session.pcuFactors[c.id] ?? c.defaultPcu}`,
    ),
  ])
  summarySheet.addRow([])

  const streamHeader = summarySheet.addRow([
    langMode === 'bilingual' ? '偵測線及方向 Stream' : 'Line & Direction',
    langMode === 'bilingual' ? '全段車次 Total Veh' : 'Total Veh',
    langMode === 'bilingual' ? '全段 PCU' : 'Total PCU',
    langMode === 'bilingual' ? '全段行人 Total Ped' : 'Total Ped',
    langMode === 'bilingual' ? '高峰時段 (PCU)' : 'Peak Hour (PCU)',
    langMode === 'bilingual' ? '高峰小時車次' : 'Peak Veh',
    langMode === 'bilingual' ? '高峰小時 PCU' : 'Peak PCU',
    'PHF (PCU)',
  ])
  styleHeaderRow(streamHeader)

  for (const s of [report.overall, ...report.streams]) {
    const r = summarySheet.addRow([
      s.key === 'ALL'
        ? langMode === 'bilingual'
          ? '全部偵測線合計 (All Streams)'
          : 'All Streams Total'
        : `${s.lineName} — ${s.directionLabel}`,
      s.totalVehicles,
      s.totalPcu,
      s.totalPedestrians,
      s.peakByPcu?.windowLabel || '-',
      s.peakByPcu?.totalVehicles ?? 0,
      s.peakByPcu?.totalPcu ?? 0,
      s.peakByPcu?.phfByPcu ?? 0,
    ])
    if (s.key === 'ALL') {
      r.font = { bold: true }
      r.fill = { type: 'pattern', pattern: 'solid', fgColor: { argb: 'FFF1F5F9' } }
    }
  }
  summarySheet.columns.forEach((col, i) => {
    col.width = i === 0 ? 32 : 16
  })

  // 2. Overall 15-min sheet + per-stream sheets
  populateStreamSheet(
    wb.addWorksheet(sanitizeSheetName('Overall 15-min', usedNames)),
    report.overall,
    session,
    langMode,
  )
  for (const s of report.streams) {
    const sheetTitle = sanitizeSheetName(`${s.lineName} ${s.directionLabel}`, usedNames)
    populateStreamSheet(wb.addWorksheet(sheetTitle), s, session, langMode)
  }

  // 3. Event Log Sheet
  const logSheet = wb.addWorksheet('Event Log')
  logSheet.views = [{ state: 'frozen', ySplit: 1 }]
  const logHeader = logSheet.addRow([
    'Event ID',
    'Real Time',
    'Clip #',
    'Clip Time',
    'Line',
    'Direction',
    'Track ID',
    langMode === 'bilingual' ? '分類 Class' : 'Class',
    'PCU',
    'YOLO Coarse',
    'Confidence',
    'Source',
    'Reviewed',
  ])
  styleHeaderRow(logHeader)

  for (const ev of events) {
    if (ev.deleted) continue
    logSheet.addRow([
      ev.id,
      new Date(ev.realTimestampMs).toLocaleTimeString([], { hour12: false }),
      ev.clipIndex + 1,
      formatDurationHms(ev.clipTimeSec),
      ev.lineName,
      ev.directionLabel,
      ev.trackId,
      formatClassLabel(ev.classId, langMode),
      session.pcuFactors[ev.classId] ?? 0,
      ev.yoloClass,
      ev.confidence,
      ev.source,
      ev.reviewed ? 'YES' : 'NO',
    ])
  }
  logSheet.columns.forEach((col, i) => {
    col.width = i === 0 ? 22 : i === 7 ? 20 : 14
  })

  return wb
}

export async function exportSurveyExcelBytes(
  session: SurveySession,
  events: CountEvent[],
  langMode: ExcelLangMode,
): Promise<Uint8Array> {
  const wb = await generateSurveyWorkbook(session, events, langMode)
  const buf = await wb.xlsx.writeBuffer()
  return new Uint8Array(buf)
}
