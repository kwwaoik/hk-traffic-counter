import { useState } from 'react'
import { t } from '../i18n/translations'
import type { AppLang } from '../types/survey'
import { HK_CLASSES } from '../types/taxonomy'
import type { StreamSummary } from '../utils/analytics'

interface FlowChartProps {
  lang: AppLang
  stream: StreamSummary
}

export function FlowChart({ lang, stream }: FlowChartProps) {
  const [metric, setMetric] = useState<'totalPcu' | 'totalVehicles'>('totalPcu')
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null)

  const bins = stream.bins
  const maxVal = Math.max(
    1,
    ...bins.map((b) => (metric === 'totalPcu' ? b.totalPcu : b.totalVehicles)),
  )

  const svgW = 760
  const svgH = 250
  const padL = 46
  const padR = 16
  const padT = 22
  const padB = 46
  const plotW = svgW - padL - padR
  const plotH = svgH - padT - padB
  const slotW = plotW / Math.max(1, bins.length)
  const barW = Math.max(10, Math.min(48, slotW * 0.62))

  // Peak hour shaded range
  const peak = metric === 'totalPcu' ? stream.peakByPcu : stream.peakByVeh

  // Modal split sorted descending
  const totalAll = Math.max(1, stream.totalVehicles + stream.totalPedestrians)
  const modalItems = HK_CLASSES.map((c) => ({
    meta: c,
    count: stream.totals[c.id] || 0,
  }))
    .filter((x) => x.count > 0)
    .sort((a, b) => b.count - a.count)

  const hoveredBin = hoveredIdx !== null ? bins[hoveredIdx] : null

  return (
    <div className="grid-2col">
      <section className="surface-card">
        <div className="card-header">
          <div>
            <h3 className="card-title">{t(lang, 'chartTitle')}</h3>
            {hoveredBin && (
              <p className="card-subtitle mono">
                {hoveredBin.label}: {hoveredBin.totalVehicles} veh • {hoveredBin.totalPcu} PCU •{' '}
                {hoveredBin.totalPedestrians} ped
              </p>
            )}
          </div>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              id="btn-chart-pcu"
              type="button"
              className={`btn btn-sm ${metric === 'totalPcu' ? 'btn-primary' : ''}`}
              onClick={() => setMetric('totalPcu')}
            >
              {t(lang, 'chartModePcu')}
            </button>
            <button
              id="btn-chart-veh"
              type="button"
              className={`btn btn-sm ${metric === 'totalVehicles' ? 'btn-primary' : ''}`}
              onClick={() => setMetric('totalVehicles')}
            >
              {t(lang, 'chartModeVeh')}
            </button>
          </div>
        </div>

        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          style={{ width: '100%', height: 'auto', display: 'block' }}
          role="img"
          aria-label={t(lang, 'chartTitle')}
        >
          {/* Peak Hour shaded zone */}
          {peak && (
            <rect
              x={padL + peak.startBinIndex * slotW}
              y={padT}
              width={(peak.endBinIndex - peak.startBinIndex + 1) * slotW}
              height={plotH}
              fill="#FEF3C7"
              rx={4}
            />
          )}

          {/* Horizontal gridlines */}
          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const y = padT + plotH * (1 - frac)
            const val = Math.round(maxVal * frac)
            return (
              <g key={frac}>
                <line
                  x1={padL}
                  y1={y}
                  x2={svgW - padR}
                  y2={y}
                  stroke="#E2E6EE"
                  strokeDasharray={frac === 0 ? undefined : '3 3'}
                />
                <text
                  x={padL - 8}
                  y={y + 4}
                  textAnchor="end"
                  fontSize={10.5}
                  fill="#64748B"
                  fontFamily="monospace"
                >
                  {val}
                </text>
              </g>
            )
          })}

          {/* Bars */}
          {bins.map((b, i) => {
            const val = metric === 'totalPcu' ? b.totalPcu : b.totalVehicles
            const bh = (val / maxVal) * plotH
            const x = padL + i * slotW + (slotW - barW) / 2
            const y = padT + plotH - bh
            const isPeak = metric === 'totalPcu' ? b.isPeakHourByPcu : b.isPeakHourByVeh
            const fill = isPeak ? '#D97706' : '#1B365D'
            return (
              <g
                key={b.binIndex}
                onMouseEnter={() => setHoveredIdx(i)}
                onMouseLeave={() => setHoveredIdx(null)}
                style={{ cursor: 'pointer' }}
              >
                <rect
                  x={x}
                  y={y}
                  width={barW}
                  height={Math.max(1, bh)}
                  rx={3}
                  fill={fill}
                  opacity={hoveredIdx === null || hoveredIdx === i ? 1 : 0.72}
                />
                <text
                  x={x + barW / 2}
                  y={Math.max(padT + 10, y - 5)}
                  textAnchor="middle"
                  fontSize={10}
                  fontWeight={600}
                  fill={isPeak ? '#92400E' : '#334155'}
                  fontFamily="monospace"
                >
                  {val}
                </text>
                <text
                  x={x + barW / 2}
                  y={padT + plotH + 16}
                  textAnchor="middle"
                  fontSize={10}
                  fill="#525C6D"
                  fontFamily="monospace"
                >
                  {b.label.split('-')[0]}
                </text>
              </g>
            )
          })}
        </svg>
      </section>

      <section className="surface-card">
        <div className="card-header">
          <h3 className="card-title">{t(lang, 'modalSplitTitle')}</h3>
          <span className="badge badge-neutral tabular">n = {totalAll}</span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
          {modalItems.map(({ meta, count }) => {
            const pct = ((count / totalAll) * 100).toFixed(1)
            return (
              <div key={meta.id} style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    fontSize: 12.5,
                  }}
                >
                  <span style={{ fontWeight: 600 }}>
                    {lang === 'zh-HK' ? `${meta.nameZh} (${meta.code})` : `${meta.code} - ${meta.nameEn}`}
                  </span>
                  <span className="mono" style={{ color: 'var(--ink-secondary)' }}>
                    {count} ({pct}%)
                  </span>
                </div>
                <div
                  style={{
                    width: '100%',
                    height: 8,
                    background: 'var(--bg-subtle)',
                    borderRadius: 999,
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      width: `${pct}%`,
                      height: '100%',
                      background: meta.color,
                      borderRadius: 999,
                    }}
                  />
                </div>
              </div>
            )
          })}
          {modalItems.length === 0 && (
            <p className="card-subtitle">
              {lang === 'zh-HK' ? '尚無計數資料' : 'No data yet'}
            </p>
          )}
        </div>
      </section>
    </div>
  )
}
