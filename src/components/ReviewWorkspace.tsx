import { CheckCircle2, Database, Layers, ListFilter } from 'lucide-react'
import { useEffect, useState } from 'react'
import { t } from '../i18n/translations'
import type {
  AppLang,
  CountEvent,
  CrossingDirection,
  FingerprintExemplar,
  LocalCropRecord,
  SurveySession,
} from '../types/survey'
import type { HkClassId } from '../types/taxonomy'
import { BankManagerPanel } from './BankManagerPanel'
import { ClusterReviewPanel } from './ClusterReviewPanel'
import { QaTablePanel } from './QaTablePanel'

interface ReviewWorkspaceProps {
  lang: AppLang
  session: SurveySession
  events: CountEvent[]
  crops: LocalCropRecord[]
  bank: FingerprintExemplar[]
  lastRescoreBanner: string
  onBatchConfirm: (eventIds: string[], classId: HkClassId) => void
  onUpdateEventClass: (eventId: string, newClass: HkClassId, teachBank: boolean) => void
  onToggleDeleteEvent: (eventId: string) => void
  onAddManualEvent: (payload: {
    lineId: string
    direction: CrossingDirection
    classId: HkClassId
    realTimestampMs: number
  }) => void
  onJumpToEvent: (ev: CountEvent) => void
  onExportBank: () => void
  onImportBankFile: (file: File) => void
  onResetBank: () => void
  onExportYoloZip: () => void
  onPurgeCrops: () => void
}

export function ReviewWorkspace({
  lang,
  session,
  events,
  crops,
  bank,
  lastRescoreBanner,
  onBatchConfirm,
  onUpdateEventClass,
  onToggleDeleteEvent,
  onAddManualEvent,
  onJumpToEvent,
  onExportBank,
  onImportBankFile,
  onResetBank,
  onExportYoloZip,
  onPurgeCrops,
}: ReviewWorkspaceProps) {
  const [subTab, setSubTab] = useState<'clusters' | 'qa' | 'bank'>('clusters')
  const [cropUrlMap, setCropUrlMap] = useState<Map<string, string>>(new Map())

  useEffect(() => {
    let cancelled = false
    const map = new Map<string, string>()
    for (const c of crops) {
      map.set(c.id, URL.createObjectURL(c.blob))
    }
    Promise.resolve().then(() => {
      if (!cancelled) setCropUrlMap(map)
    })
    return () => {
      cancelled = true
      for (const u of map.values()) {
        URL.revokeObjectURL(u)
      }
    }
  }, [crops])

  const pendingCount = events.filter((e) => !e.deleted && e.needsReview && !e.reviewed).length

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {lastRescoreBanner && (
        <div id="live-rescore-banner" className="notice-banner notice-emerald">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
            <CheckCircle2 size={16} />
            <strong>{lastRescoreBanner}</strong>
          </span>
        </div>
      )}

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
          flexWrap: 'wrap',
        }}
      >
        <div className="subtab-bar">
          <button
            id="subtab-clusters"
            type="button"
            className={`subtab-btn ${subTab === 'clusters' ? 'is-active' : ''}`}
            onClick={() => setSubTab('clusters')}
          >
            <Layers size={14} />
            {t(lang, 'tabClusterReview')}
            {pendingCount > 0 && <span className="badge badge-amber tabular">{pendingCount}</span>}
          </button>

          <button
            id="subtab-qa"
            type="button"
            className={`subtab-btn ${subTab === 'qa' ? 'is-active' : ''}`}
            onClick={() => setSubTab('qa')}
          >
            <ListFilter size={14} />
            {t(lang, 'tabQaTable')}
            <span className="badge badge-neutral tabular">{events.length}</span>
          </button>

          <button
            id="subtab-bank"
            type="button"
            className={`subtab-btn ${subTab === 'bank' ? 'is-active' : ''}`}
            onClick={() => setSubTab('bank')}
          >
            <Database size={14} />
            {t(lang, 'tabBankManager')}
            <span className="badge badge-navy tabular">{bank.length}</span>
          </button>
        </div>
      </div>

      {subTab === 'clusters' && (
        <ClusterReviewPanel
          lang={lang}
          events={events}
          cropUrlMap={cropUrlMap}
          crops={crops}
          onBatchConfirm={onBatchConfirm}
          onJumpToEvent={onJumpToEvent}
          onOpenQaTable={() => setSubTab('qa')}
        />
      )}

      {subTab === 'qa' && (
        <QaTablePanel
          lang={lang}
          session={session}
          events={events}
          cropUrlMap={cropUrlMap}
          onUpdateEventClass={onUpdateEventClass}
          onToggleDeleteEvent={onToggleDeleteEvent}
          onAddManualEvent={onAddManualEvent}
          onJumpToEvent={onJumpToEvent}
        />
      )}

      {subTab === 'bank' && (
        <BankManagerPanel
          lang={lang}
          bank={bank}
          crops={crops}
          onExportBank={onExportBank}
          onImportBankFile={onImportBankFile}
          onResetBank={onResetBank}
          onExportYoloZip={onExportYoloZip}
          onPurgeCrops={onPurgeCrops}
        />
      )}
    </div>
  )
}
