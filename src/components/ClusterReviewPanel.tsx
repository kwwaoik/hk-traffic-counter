import { Check, CheckCircle2, Layers, Sparkles } from 'lucide-react'
import { useMemo, useState } from 'react'
import { clusterUnreviewedEvents } from '../ai/clustering'
import { t } from '../i18n/translations'
import type { AppLang, CountEvent, LocalCropRecord } from '../types/survey'
import { HK_CLASSES, HK_CLASS_MAP, type HkClassId } from '../types/taxonomy'
import { formatTimeHm } from '../utils/analytics'

interface ClusterReviewPanelProps {
  lang: AppLang
  events: CountEvent[]
  cropUrlMap: Map<string, string>
  crops: LocalCropRecord[]
  onBatchConfirm: (eventIds: string[], classId: HkClassId) => void
  onJumpToEvent: (ev: CountEvent) => void
  onOpenQaTable?: () => void
}

export function ClusterReviewPanel({
  lang,
  events,
  cropUrlMap,
  onBatchConfirm,
  onJumpToEvent,
  onOpenQaTable,
}: ClusterReviewPanelProps) {
  const clusters = useMemo(() => clusterUnreviewedEvents(events), [events])
  const [deselectedIds, setDeselectedIds] = useState<Set<string>>(new Set())

  const toggleItem = (id: string) => {
    setDeselectedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  if (clusters.length === 0) {
    const activeCount = events.filter((e) => !e.deleted).length
    return (
      <div className="surface-card" style={{ textAlign: 'center', padding: 36 }}>
        <CheckCircle2 size={34} color="var(--emerald-ok)" style={{ marginBottom: 8 }} />
        <h3 style={{ fontSize: 15, marginBottom: 4 }}>{t(lang, 'clusterEmpty')}</h3>
        <p className="card-subtitle" style={{ marginBottom: onOpenQaTable ? 14 : 0 }}>
          {lang === 'zh-HK'
            ? `已確認及自動確認的車輛（目前共 ${activeCount} 筆）均保存在「抽查與誤差修正」，可隨時抽查、修改車種或修正指紋庫。`
            : `All confirmed and auto-confirmed targets (${activeCount} active events) are saved in QA Inspection, where you can review or edit any class anytime.`}
        </p>
        {onOpenQaTable && (
          <button
            id="btn-cluster-open-qa"
            type="button"
            className="btn btn-primary btn-sm"
            onClick={onOpenQaTable}
          >
            {lang === 'zh-HK' ? `前往「抽查與誤差修正」檢視全部車輛 (${activeCount})` : `Open QA Inspection Table (${activeCount})`}
          </button>
        )}
      </div>
    )
  }

  return (
    <div className="cluster-list">
      {clusters.map((cluster, idx) => {
        const selectedIds = cluster.events
          .filter((e) => !deselectedIds.has(e.id))
          .map((e) => e.id)
        const suggestedMeta = HK_CLASS_MAP[cluster.suggestedClass]

        return (
          <div key={cluster.id} className="cluster-card" id={`cluster-card-${idx}`}>
            <div className="card-header" style={{ marginBottom: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <span className="badge badge-navy">
                  <Layers size={12} />#{idx + 1}
                </span>
                <strong style={{ fontSize: 14 }}>
                  {lang === 'zh-HK'
                    ? `相似外觀車輛群組（${cluster.events.length} 架）`
                    : `Visual Cluster (${cluster.events.length} items)`}
                </strong>
                <span className="badge badge-amber">
                  {lang === 'zh-HK' ? 'AI 初步猜測：' : 'AI Guess: '}
                  {lang === 'zh-HK' ? suggestedMeta.nameZh : suggestedMeta.code} (
                  {Math.round(cluster.avgConfidence * 100)}%)
                </span>
              </div>

              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    const next = new Set(deselectedIds)
                    cluster.events.forEach((e) => next.delete(e.id))
                    setDeselectedIds(next)
                  }}
                >
                  {t(lang, 'clusterSelectAll')}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    const next = new Set(deselectedIds)
                    cluster.events.forEach((e) => next.add(e.id))
                    setDeselectedIds(next)
                  }}
                >
                  {t(lang, 'clusterDeselectAll')}
                </button>
              </div>
            </div>

            <div className="cluster-thumbs">
              {cluster.events.map((ev) => {
                const isSelected = !deselectedIds.has(ev.id)
                const thumbUrl = ev.cropId ? cropUrlMap.get(ev.cropId) : undefined
                return (
                  <div
                    key={ev.id}
                    className={`thumb-tile ${isSelected ? 'is-selected' : ''}`}
                    onClick={() => toggleItem(ev.id)}
                  >
                    {thumbUrl ? (
                      <img src={thumbUrl} alt={`Track ${ev.trackId}`} />
                    ) : (
                      <div
                        style={{
                          height: 82,
                          display: 'grid',
                          placeItems: 'center',
                          color: '#CBD5E1',
                          fontSize: 11,
                        }}
                      >
                        #{ev.trackId} {ev.yoloClass}
                      </div>
                    )}
                    <div className="thumb-caption">
                      <span className="mono">
                        {formatTimeHm(ev.realTimestampMs)} • {ev.yoloClass} • {Math.round(ev.confidence * 100)}%
                      </span>
                      <button
                        type="button"
                        style={{
                          border: 'none',
                          background: 'transparent',
                          padding: 0,
                          color: 'var(--navy-primary)',
                          fontSize: 11,
                          fontWeight: 700,
                        }}
                        title={t(lang, 'qaJumpToVideo')}
                        onClick={(e) => {
                          e.stopPropagation()
                          onJumpToEvent(ev)
                        }}
                      >
                        {isSelected ? <Check size={13} /> : '跳片'}
                      </button>
                    </div>
                  </div>
                )
              })}
            </div>

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                flexWrap: 'wrap',
                paddingTop: 8,
                borderTop: '1px solid var(--border-hairline)',
              }}
            >
              <span
                style={{
                  fontSize: 12.5,
                  fontWeight: 600,
                  color: 'var(--ink-secondary)',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 5,
                  marginRight: 4,
                }}
              >
                <Sparkles size={13} color="var(--amber-peak)" />
                {t(lang, 'clusterAssignAll')} ({selectedIds.length})
              </span>
              {HK_CLASSES.map((c) => {
                const isSuggested = c.id === cluster.suggestedClass
                return (
                  <button
                    key={c.id}
                    id={`btn-cluster-${idx}-assign-${c.id}`}
                    type="button"
                    disabled={selectedIds.length === 0}
                    className={`btn btn-sm ${isSuggested ? 'btn-primary' : ''}`}
                    style={
                      !isSuggested
                        ? { borderLeft: `3px solid ${c.color}` }
                        : undefined
                    }
                    onClick={() => {
                      setDeselectedIds(new Set())
                      onBatchConfirm(selectedIds, c.id)
                    }}
                  >
                    {lang === 'zh-HK' ? `${c.shortZh} (${c.code})` : c.code}
                  </button>
                )
              })}
            </div>
          </div>
        )
      })}
    </div>
  )
}
