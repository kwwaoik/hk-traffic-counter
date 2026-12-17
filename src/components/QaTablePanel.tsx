import { Play, Plus, RotateCcw, Trash2, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { t } from '../i18n/translations'
import type { AppLang, CountEvent, CrossingDirection, SurveySession } from '../types/survey'
import { HK_CLASSES, HK_CLASS_MAP, type HkClassId } from '../types/taxonomy'
import { formatDurationHms } from '../utils/analytics'

interface QaTablePanelProps {
  lang: AppLang
  session: SurveySession
  events: CountEvent[]
  cropUrlMap: Map<string, string>
  onUpdateEventClass: (eventId: string, newClass: HkClassId, teachBank: boolean) => void
  onToggleDeleteEvent: (eventId: string) => void
  onAddManualEvent: (payload: {
    lineId: string
    direction: CrossingDirection
    classId: HkClassId
    realTimestampMs: number
  }) => void
  onJumpToEvent: (ev: CountEvent) => void
}

export function QaTablePanel({
  lang,
  session,
  events,
  cropUrlMap,
  onUpdateEventClass,
  onToggleDeleteEvent,
  onAddManualEvent,
  onJumpToEvent,
}: QaTablePanelProps) {
  const [filterLine, setFilterLine] = useState<string>('ALL')
  const [filterClass, setFilterClass] = useState<string>('ALL')
  const [filterSource, setFilterSource] = useState<string>('ALL')
  const [onlyNeedsReview, setOnlyNeedsReview] = useState<boolean>(false)
  const [teachBankOnEdit, setTeachBankOnEdit] = useState<boolean>(true)
  const [page, setPage] = useState(0)

  // Manual +1 Modal state
  const [manualOpen, setManualOpen] = useState(false)
  const [manualLineId, setManualLineId] = useState(session.lines[0]?.id || 'whole_frame')
  const [manualDir, setManualDir] = useState<CrossingDirection>(
    session.lines[0] ? 'AB' : 'WHOLE',
  )
  const [manualClass, setManualClass] = useState<HkClassId>('PC')
  const [manualTimeStr, setManualTimeStr] = useState(() => {
    const d = new Date(session.startTimeMs)
    return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
  })

  const filtered = useMemo(() => {
    return events.filter((e) => {
      if (filterLine !== 'ALL' && e.lineId !== filterLine) return false
      if (filterClass !== 'ALL' && e.classId !== filterClass) return false
      if (filterSource !== 'ALL' && e.source !== filterSource) return false
      if (onlyNeedsReview && (!e.needsReview || e.reviewed || e.deleted)) return false
      return true
    })
  }, [events, filterLine, filterClass, filterSource, onlyNeedsReview])

  const pageSize = 50
  const maxPage = Math.max(0, Math.ceil(filtered.length / pageSize) - 1)
  const currentPage = Math.min(page, maxPage)
  const visibleRows = filtered.slice(currentPage * pageSize, (currentPage + 1) * pageSize)

  const handleManualSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    const [hh, mm] = manualTimeStr.split(':').map(Number)
    const d = new Date(session.startTimeMs)
    if (!Number.isNaN(hh) && !Number.isNaN(mm)) {
      d.setHours(hh, mm, 0, 0)
    }
    onAddManualEvent({
      lineId: manualLineId,
      direction: manualLineId === 'whole_frame' ? 'WHOLE' : manualDir,
      classId: manualClass,
      realTimestampMs: d.getTime(),
    })
    setManualOpen(false)
  }

  return (
    <div className="surface-card">
      <div className="card-header">
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <select
            id="qa-filter-line"
            className="select"
            style={{ width: 'auto' }}
            value={filterLine}
            onChange={(e) => {
              setFilterLine(e.target.value)
              setPage(0)
            }}
          >
            <option value="ALL">
              {t(lang, 'qaFilterLine')}: {lang === 'zh-HK' ? '全部' : 'All'}
            </option>
            {session.lines.map((l) => (
              <option key={l.id} value={l.id}>
                {l.name}
              </option>
            ))}
            <option value="whole_frame">全畫面 (Whole Frame)</option>
          </select>

          <select
            id="qa-filter-class"
            className="select"
            style={{ width: 'auto' }}
            value={filterClass}
            onChange={(e) => {
              setFilterClass(e.target.value)
              setPage(0)
            }}
          >
            <option value="ALL">
              {t(lang, 'qaFilterClass')}: {lang === 'zh-HK' ? '全部' : 'All'}
            </option>
            {HK_CLASSES.map((c) => (
              <option key={c.id} value={c.id}>
                {lang === 'zh-HK' ? `${c.nameZh} (${c.code})` : c.code}
              </option>
            ))}
          </select>

          <select
            id="qa-filter-source"
            className="select"
            style={{ width: 'auto' }}
            value={filterSource}
            onChange={(e) => {
              setFilterSource(e.target.value)
              setPage(0)
            }}
          >
            <option value="ALL">
              {t(lang, 'qaFilterSource')}: {lang === 'zh-HK' ? '全部' : 'All'}
            </option>
            <option value="ai">AI</option>
            <option value="reviewed">Reviewed</option>
            <option value="manual">Manual (+1)</option>
          </select>

          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 12.5 }}>
            <input
              id="qa-chk-needs-review"
              type="checkbox"
              checked={onlyNeedsReview}
              onChange={(e) => {
                setOnlyNeedsReview(e.target.checked)
                setPage(0)
              }}
            />
            {t(lang, 'qaFilterOnlyNeedsReview')}
          </label>

          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 12.5 }}>
            <input
              id="qa-chk-teach-bank"
              type="checkbox"
              checked={teachBankOnEdit}
              onChange={(e) => setTeachBankOnEdit(e.target.checked)}
            />
            {t(lang, 'qaSaveToBank')}
          </label>
        </div>

        <button
          id="btn-qa-manual-add"
          type="button"
          className="btn btn-primary btn-sm"
          onClick={() => setManualOpen(true)}
        >
          <Plus size={14} />
          {t(lang, 'qaManualAddBtn')}
        </button>
      </div>

      <div className="table-wrap" style={{ maxHeight: 540 }}>
        <table className="data-table">
          <thead>
            <tr>
              <th>{lang === 'zh-HK' ? '截圖' : 'Crop'}</th>
              <th>{lang === 'zh-HK' ? '真實時間 / 片段' : 'Time / Clip'}</th>
              <th>{lang === 'zh-HK' ? '偵測線及方向' : 'Line & Direction'}</th>
              <th>{lang === 'zh-HK' ? '車種分類 (可直接修改)' : 'Class (Inline Edit)'}</th>
              <th className="num">{lang === 'zh-HK' ? '信心度' : 'Conf.'}</th>
              <th>{lang === 'zh-HK' ? '狀態 / 來源' : 'Status'}</th>
              <th>{lang === 'zh-HK' ? '操作' : 'Actions'}</th>
            </tr>
          </thead>
          <tbody>
            {visibleRows.map((ev) => {
              const thumb = ev.cropId ? cropUrlMap.get(ev.cropId) : undefined
              const meta = HK_CLASS_MAP[ev.classId]
              const clock = new Date(ev.realTimestampMs).toLocaleTimeString([], { hour12: false })
              return (
                <tr key={ev.id} className={ev.deleted ? 'is-deleted-row' : ''}>
                  <td>
                    {thumb ? (
                      <img
                        src={thumb}
                        alt={`Track ${ev.trackId}`}
                        className="qa-thumb"
                        title={t(lang, 'qaJumpToVideo')}
                        onClick={() => onJumpToEvent(ev)}
                      />
                    ) : (
                      <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                        #{ev.trackId}
                      </span>
                    )}
                  </td>
                  <td className="mono">
                    <div>{clock}</div>
                    <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                      Clip #{ev.clipIndex + 1} @ {formatDurationHms(ev.clipTimeSec)}
                    </div>
                  </td>
                  <td>
                    <div>{ev.lineName}</div>
                    <div style={{ fontSize: 11, color: 'var(--ink-secondary)' }}>
                      {ev.directionLabel}
                    </div>
                  </td>
                  <td>
                    <select
                      className="select"
                      style={{
                        padding: '4px 7px',
                        fontSize: 12,
                        borderLeft: `4px solid ${meta.color}`,
                        width: 165,
                      }}
                      value={ev.classId}
                      disabled={ev.deleted}
                      onChange={(e) =>
                        onUpdateEventClass(ev.id, e.target.value as HkClassId, teachBankOnEdit)
                      }
                    >
                      {HK_CLASSES.map((c) => (
                        <option key={c.id} value={c.id}>
                          {lang === 'zh-HK' ? `${c.nameZh} (${c.code})` : `${c.code} - ${c.nameEn}`}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="num mono">{Math.round(ev.confidence * 100)}%</td>
                  <td>
                    {ev.deleted ? (
                      <span className="badge badge-red">
                        {lang === 'zh-HK' ? '已刪除誤數' : 'Deleted'}
                      </span>
                    ) : ev.source === 'manual' ? (
                      <span className="badge badge-emerald">+1 Manual</span>
                    ) : ev.reviewed ? (
                      <span className="badge badge-emerald">
                        {lang === 'zh-HK' ? '已確認' : 'Reviewed'}
                      </span>
                    ) : ev.needsReview ? (
                      <span className="badge badge-amber">
                        {lang === 'zh-HK' ? '待覆核' : 'Needs Review'}
                      </span>
                    ) : (
                      <span className="badge badge-navy">AI ({ev.yoloClass})</span>
                    )}
                  </td>
                  <td>
                    <div style={{ display: 'flex', gap: 5 }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        title={t(lang, 'qaJumpToVideo')}
                        onClick={() => onJumpToEvent(ev)}
                      >
                        <Play size={12} />
                      </button>
                      <button
                        type="button"
                        className={`btn btn-sm ${ev.deleted ? '' : 'btn-danger'}`}
                        title={ev.deleted ? t(lang, 'qaRestore') : t(lang, 'qaDelete')}
                        onClick={() => onToggleDeleteEvent(ev.id)}
                      >
                        {ev.deleted ? <RotateCcw size={12} /> : <Trash2 size={12} />}
                      </button>
                    </div>
                  </td>
                </tr>
              )
            })}
            {visibleRows.length === 0 && (
              <tr>
                <td colSpan={7} style={{ textAlign: 'center', padding: 24, color: 'var(--ink-muted)' }}>
                  {lang === 'zh-HK' ? '沒有符合篩選條件的計數事件' : 'No matching events'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {filtered.length > pageSize && (
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            marginTop: 10,
            fontSize: 12,
          }}
        >
          <span>
            {lang === 'zh-HK'
              ? `顯示 ${currentPage * pageSize + 1}–${Math.min(
                  filtered.length,
                  (currentPage + 1) * pageSize,
                )} / 共 ${filtered.length} 筆`
              : `Showing ${currentPage * pageSize + 1}-${Math.min(
                  filtered.length,
                  (currentPage + 1) * pageSize,
                )} of ${filtered.length}`}
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="btn btn-sm"
              disabled={currentPage === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
            >
              Prev
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={currentPage >= maxPage}
              onClick={() => setPage((p) => Math.min(maxPage, p + 1))}
            >
              Next
            </button>
          </div>
        </div>
      )}

      {manualOpen && (
        <div className="modal-backdrop" role="dialog" aria-modal="true">
          <div className="modal-panel" style={{ maxWidth: 440 }}>
            <div className="card-header">
              <h3 className="card-title">{t(lang, 'qaManualAddTitle')}</h3>
              <button type="button" className="btn btn-sm" onClick={() => setManualOpen(false)}>
                <X size={14} />
              </button>
            </div>
            <form onSubmit={handleManualSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="field">
                <label htmlFor="manual-line" className="field-label">
                  {t(lang, 'qaFilterLine')}
                </label>
                <select
                  id="manual-line"
                  className="select"
                  value={manualLineId}
                  onChange={(e) => setManualLineId(e.target.value)}
                >
                  {session.lines.map((l) => (
                    <option key={l.id} value={l.id}>
                      {l.name}
                    </option>
                  ))}
                  <option value="whole_frame">全畫面 (Whole Frame)</option>
                </select>
              </div>

              {manualLineId !== 'whole_frame' && (
                <div className="field">
                  <label htmlFor="manual-dir" className="field-label">
                    {lang === 'zh-HK' ? '方向' : 'Direction'}
                  </label>
                  <select
                    id="manual-dir"
                    className="select"
                    value={manualDir}
                    onChange={(e) => setManualDir(e.target.value as CrossingDirection)}
                  >
                    <option value="AB">
                      {session.lines.find((l) => l.id === manualLineId)?.dirABLabel || 'A→B'}
                    </option>
                    <option value="BA">
                      {session.lines.find((l) => l.id === manualLineId)?.dirBALabel || 'B→A'}
                    </option>
                  </select>
                </div>
              )}

              <div className="field">
                <label htmlFor="manual-class" className="field-label">
                  {t(lang, 'qaFilterClass')}
                </label>
                <select
                  id="manual-class"
                  className="select"
                  value={manualClass}
                  onChange={(e) => setManualClass(e.target.value as HkClassId)}
                >
                  {HK_CLASSES.map((c) => (
                    <option key={c.id} value={c.id}>
                      {lang === 'zh-HK' ? `${c.nameZh} (${c.code})` : `${c.code} - ${c.nameEn}`}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label htmlFor="manual-time" className="field-label">
                  {lang === 'zh-HK' ? '時間 (HH:MM)' : 'Clock Time (HH:MM)'}
                </label>
                <input
                  id="manual-time"
                  type="time"
                  className="input mono"
                  value={manualTimeStr}
                  onChange={(e) => setManualTimeStr(e.target.value)}
                />
              </div>

              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 6 }}>
                <button type="button" className="btn" onClick={() => setManualOpen(false)}>
                  {lang === 'zh-HK' ? '取消' : 'Cancel'}
                </button>
                <button id="btn-manual-submit" type="submit" className="btn btn-primary">
                  {lang === 'zh-HK' ? '確認補加 (+1)' : 'Add (+1)'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}
