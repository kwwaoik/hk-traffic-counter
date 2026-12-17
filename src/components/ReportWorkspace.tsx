import { Download, FileSpreadsheet, RotateCcw } from 'lucide-react'
import { useMemo, useState } from 'react'
import { t } from '../i18n/translations'
import type { AppLang, CountEvent, SurveySession } from '../types/survey'
import {
  DEFAULT_PCU_FACTORS,
  HK_VEHICLE_CLASSES,
  type HkClassId,
} from '../types/taxonomy'
import { buildSurveyAnalytics } from '../utils/analytics'
import { exportSurveyExcelBytes, type ExcelLangMode } from '../utils/excelExport'
import { FlowChart } from './FlowChart'

interface ReportWorkspaceProps {
  lang: AppLang
  session: SurveySession
  events: CountEvent[]
  onUpdatePcuFactors: (factors: Record<HkClassId, number>) => void
}

export function ReportWorkspace({
  lang,
  session,
  events,
  onUpdatePcuFactors,
}: ReportWorkspaceProps) {
  const [selectedStreamKey, setSelectedStreamKey] = useState<string>('ALL')
  const [excelLang, setExcelLang] = useState<ExcelLangMode>('bilingual')
  const [exporting, setExporting] = useState(false)

  const report = useMemo(() => buildSurveyAnalytics(session, events), [session, events])
  const activeStream =
    selectedStreamKey === 'ALL'
      ? report.overall
      : report.streams.find((s) => s.key === selectedStreamKey) || report.overall

  const handleExportExcel = async () => {
    setExporting(true)
    try {
      const bytes = await exportSurveyExcelBytes(session, events, excelLang)
      const copy = new Uint8Array(bytes.byteLength)
      copy.set(bytes)
      const blob = new Blob([copy], {
        type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
      })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      const asciiSlug = session.name
        .replace(/[^\w-]+/g, '_')
        .replace(/^_+|_+$/g, '')
        .slice(0, 32)
      const fileStem = asciiSlug || `hk_traffic_${session.id.slice(0, 12)}`
      a.href = url
      a.download = `${fileStem}_${excelLang}.xlsx`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      window.setTimeout(() => URL.revokeObjectURL(url), 5000)
    } finally {
      setExporting(false)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Export & Stream Filter Header */}
      <section className="surface-card">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
            <label htmlFor="select-report-stream" className="field-label">
              {lang === 'zh-HK' ? '檢視偵測線 / 方向：' : 'Stream:'}
            </label>
            <select
              id="select-report-stream"
              className="select"
              style={{ width: 'auto', minWidth: 230 }}
              value={selectedStreamKey}
              onChange={(e) => setSelectedStreamKey(e.target.value)}
            >
              <option value="ALL">
                {lang === 'zh-HK' ? '全部偵測線合計 (All Streams)' : 'All Streams Total'}
              </option>
              {report.streams.map((s) => (
                <option key={s.key} value={s.key}>
                  {s.lineName} — {s.directionLabel}
                </option>
              ))}
            </select>
          </div>

          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <select
              id="select-excel-lang"
              className="select"
              style={{ width: 'auto' }}
              value={excelLang}
              onChange={(e) => setExcelLang(e.target.value as ExcelLangMode)}
            >
              <option value="bilingual">{t(lang, 'exportLangBilingual')}</option>
              <option value="en">{t(lang, 'exportLangEn')}</option>
            </select>

            <button
              id="btn-export-excel"
              type="button"
              className="btn btn-primary"
              disabled={exporting}
              onClick={handleExportExcel}
            >
              <FileSpreadsheet size={15} />
              <Download size={14} />
              {t(lang, 'exportExcelBtn')}
            </button>
          </div>
        </div>
      </section>

      {/* Peak Hour KPI Strip */}
      <div className="kpi-grid">
        <div className="kpi-card is-peak">
          <span className="kpi-label">{t(lang, 'peakHourWindow')}</span>
          <span id="kpi-peak-window" className="kpi-value mono">
            {activeStream.peakByPcu?.windowLabel || '-'}
          </span>
          <span className="kpi-foot">
            {lang === 'zh-HK' ? '按總 PCU 滑動 4×15 分鐘計算' : 'Sliding 4×15-min max PCU'}
          </span>
        </div>

        <div className="kpi-card is-peak">
          <span className="kpi-label">{t(lang, 'peakHourVeh')}</span>
          <span id="kpi-peak-veh" className="kpi-value tabular">
            {activeStream.peakByPcu?.totalVehicles ?? 0}
          </span>
          <span className="kpi-foot">
            {lang === 'zh-HK' ? '高峰小時行人：' : 'Peak Ped: '}
            <strong className="tabular">{activeStream.peakByPcu?.totalPedestrians ?? 0}</strong>
          </span>
        </div>

        <div className="kpi-card is-peak">
          <span className="kpi-label">{t(lang, 'peakHourPcu')}</span>
          <span id="kpi-peak-pcu" className="kpi-value tabular">
            {activeStream.peakByPcu?.totalPcu ?? 0}
          </span>
          <span className="kpi-foot">
            {t(lang, 'peakHourFactor')}: <strong className="mono">{activeStream.peakByPcu?.phfByPcu ?? 0}</strong>
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">{t(lang, 'totalVehicles')}</span>
          <span id="kpi-total-veh" className="kpi-value tabular">
            {activeStream.totalVehicles}
          </span>
          <span className="kpi-foot">
            {lang === 'zh-HK' ? '全段總 PCU：' : 'Total PCU: '}
            <strong className="tabular">{activeStream.totalPcu}</strong>
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">{t(lang, 'totalPedestrians')}</span>
          <span id="kpi-total-ped" className="kpi-value tabular">
            {activeStream.totalPedestrians}
          </span>
          <span className="kpi-foot">
            {lang === 'zh-HK' ? '已覆核/修正項目：' : 'Reviewed: '}
            <strong className="tabular">{report.reviewedCount}</strong>
          </span>
        </div>
      </div>

      {/* Editable HK TD PCU Factor Strip */}
      <section className="surface-card">
        <div className="card-header">
          <h3 className="card-title">{t(lang, 'pcuEditorTitle')}</h3>
          <button
            id="btn-reset-pcu"
            type="button"
            className="btn btn-sm"
            onClick={() => onUpdatePcuFactors({ ...DEFAULT_PCU_FACTORS })}
          >
            <RotateCcw size={13} />
            {lang === 'zh-HK' ? '還原運輸署預設值' : 'Reset HK TD Defaults'}
          </button>
        </div>

        <div className="pcu-grid">
          {HK_VEHICLE_CLASSES.map((c) => (
            <label key={c.id} className="pcu-item" htmlFor={`pcu-input-${c.id}`}>
              <span style={{ fontWeight: 600 }}>
                {lang === 'zh-HK' ? c.shortZh : c.code} ({c.code})
              </span>
              <input
                id={`pcu-input-${c.id}`}
                type="number"
                step="0.1"
                min="0"
                max="10"
                value={session.pcuFactors[c.id] ?? c.defaultPcu}
                onChange={(e) => {
                  const val = Math.max(0, Number(e.target.value) || 0)
                  onUpdatePcuFactors({
                    ...session.pcuFactors,
                    [c.id]: val,
                  })
                }}
              />
            </label>
          ))}
        </div>
      </section>

      <FlowChart lang={lang} stream={activeStream} />

      {/* 15-Minute Breakdown Table */}
      <section className="surface-card">
        <div className="card-header">
          <h3 className="card-title">{t(lang, 'tableTitle')}</h3>
          <span className="badge badge-amber">
            {lang === 'zh-HK' ? '黃色底色 = 最高峰 1 小時時段' : 'Amber rows = Peak Hour Window'}
          </span>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>{lang === 'zh-HK' ? '時段 (15分鐘)' : '15-Min Slot'}</th>
                {HK_VEHICLE_CLASSES.map((c) => (
                  <th key={c.id} className="num">
                    {lang === 'zh-HK' ? (
                      <>
                        <div>{c.shortZh}</div>
                        <div style={{ fontSize: 10, color: 'var(--ink-muted)' }}>{c.code}</div>
                      </>
                    ) : (
                      c.code
                    )}
                  </th>
                ))}
                <th className="num">{lang === 'zh-HK' ? '總車次' : 'Veh'}</th>
                <th className="num">PCU</th>
                <th className="num">{lang === 'zh-HK' ? '行人 Ped' : 'Ped'}</th>
                <th>{lang === 'zh-HK' ? '高峰' : 'Peak'}</th>
              </tr>
            </thead>
            <tbody>
              {activeStream.bins.map((b) => (
                <tr key={b.binIndex} className={b.isPeakHourByPcu ? 'is-peak-row' : ''}>
                  <td className="mono">{b.label}</td>
                  {HK_VEHICLE_CLASSES.map((c) => (
                    <td key={c.id} className="num">
                      {b.counts[c.id] || 0}
                    </td>
                  ))}
                  <td className="num" style={{ fontWeight: 700 }}>
                    {b.totalVehicles}
                  </td>
                  <td className="num" style={{ fontWeight: 700 }}>
                    {b.totalPcu.toFixed(1)}
                  </td>
                  <td className="num">{b.totalPedestrians}</td>
                  <td>
                    {b.isPeakHourByPcu && (
                      <span className="badge badge-amber">PEAK</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr className="total-row">
                <td>{lang === 'zh-HK' ? '全段合計 Total' : 'Total'}</td>
                {HK_VEHICLE_CLASSES.map((c) => (
                  <td key={c.id} className="num">
                    {activeStream.totals[c.id] || 0}
                  </td>
                ))}
                <td className="num">{activeStream.totalVehicles}</td>
                <td className="num">{activeStream.totalPcu.toFixed(1)}</td>
                <td className="num">{activeStream.totalPedestrians}</td>
                <td></td>
              </tr>
              {activeStream.peakByPcu && (
                <tr className="peak-total-row">
                  <td className="mono">
                    {lang === 'zh-HK'
                      ? `高峰小時 (${activeStream.peakByPcu.windowLabel})`
                      : `Peak (${activeStream.peakByPcu.windowLabel})`}
                  </td>
                  {HK_VEHICLE_CLASSES.map((c) => (
                    <td key={c.id} className="num">
                      {activeStream.peakByPcu!.classTotals[c.id] || 0}
                    </td>
                  ))}
                  <td className="num">{activeStream.peakByPcu.totalVehicles}</td>
                  <td className="num">{activeStream.peakByPcu.totalPcu.toFixed(1)}</td>
                  <td className="num">{activeStream.peakByPcu.totalPedestrians}</td>
                  <td className="mono">PHF {activeStream.peakByPcu.phfByPcu}</td>
                </tr>
              )}
            </tfoot>
          </table>
        </div>
      </section>
    </div>
  )
}
