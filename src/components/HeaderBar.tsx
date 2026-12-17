import {
  Activity,
  BarChart3,
  CheckSquare,
  Cpu,
  Database,
  Globe,
  HardDriveDownload,
  Plus,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
} from 'lucide-react'
import { t } from '../i18n/translations'
import type { AppLang, InferenceBackend, SurveySession } from '../types/survey'

export type WorkspaceTab = 'setup' | 'analyze' | 'review' | 'report'

interface HeaderBarProps {
  lang: AppLang
  onToggleLang: () => void
  activeTab: WorkspaceTab
  onSelectTab: (tab: WorkspaceTab) => void
  sessions: SurveySession[]
  activeSession: SurveySession
  onSelectSession: (id: string) => void
  onCreateSession: () => void
  onDeleteSession: (id: string) => void
  onLoadDemo: () => void
  onOpenModels: () => void
  backend: InferenceBackend | null
  wasmThreads: number
  modelsReady: boolean
  pendingReviewCount: number
}

export function HeaderBar({
  lang,
  onToggleLang,
  activeTab,
  onSelectTab,
  sessions,
  activeSession,
  onSelectSession,
  onCreateSession,
  onDeleteSession,
  onLoadDemo,
  onOpenModels,
  backend,
  wasmThreads,
  modelsReady,
  pendingReviewCount,
}: HeaderBarProps) {
  const isCoi = typeof window !== 'undefined' && Boolean(window.crossOriginIsolated)
  const expectedCores =
    typeof navigator !== 'undefined'
      ? Math.min(6, Math.max(2, (navigator.hardwareConcurrency || 4) - 1))
      : 4

  const backendBadgeLabel = modelsReady
    ? backend === 'webgpu'
      ? t(lang, 'backendWebgpu')
      : wasmThreads > 1
        ? lang === 'zh-HK'
          ? `CPU WASM (${wasmThreads} 核 SIMD)`
          : `CPU WASM (${wasmThreads} Threads)`
        : lang === 'zh-HK'
          ? 'CPU WASM (單核)'
          : 'CPU WASM (1 Thread)'
    : isCoi
      ? lang === 'zh-HK'
        ? `待載入模型・${expectedCores} 核加速就緒`
        : `Not Loaded • ${expectedCores}-Core Ready`
      : t(lang, 'backendNotLoaded')

  return (
    <>
      <header className="app-header">
        <div className="header-inner">
          <div className="brand-group">
            <div className="brand-mark" aria-hidden="true">
              <Activity size={18} />
            </div>
            <div>
              <h1 className="brand-title">{t(lang, 'appName')}</h1>
              <p className="brand-sub">{t(lang, 'appSubtitle')}</p>
            </div>
          </div>

          <div className="header-controls">
            <label htmlFor="session-select" className="sr-only">
              Survey Session
            </label>
            <select
              id="session-select"
              className="select"
              style={{ width: 'auto', maxWidth: 260 }}
              value={activeSession.id}
              onChange={(e) => onSelectSession(e.target.value)}
            >
              {sessions.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>

            <button
              id="btn-new-survey"
              type="button"
              className="btn btn-sm"
              onClick={onCreateSession}
            >
              <Plus size={14} />
              {t(lang, 'newSurvey')}
            </button>

            {sessions.length > 1 && (
              <button
                id="btn-delete-survey"
                type="button"
                className="btn btn-sm btn-danger"
                title={lang === 'zh-HK' ? '刪除此專案' : 'Delete Session'}
                onClick={() => onDeleteSession(activeSession.id)}
              >
                <Trash2 size={14} />
              </button>
            )}

            <button
              id="btn-load-demo"
              type="button"
              className="btn btn-sm btn-amber"
              onClick={onLoadDemo}
            >
              <Database size={14} />
              {t(lang, 'loadDemo')}
            </button>

            <button
              id="btn-model-manager"
              type="button"
              className="btn btn-sm"
              onClick={onOpenModels}
            >
              <HardDriveDownload size={14} />
              {t(lang, 'modelSettings')}
            </button>

            <span
              id="backend-status-badge"
              className={`badge ${
                modelsReady
                  ? backend === 'webgpu'
                    ? 'badge-emerald'
                    : wasmThreads > 1
                      ? 'badge-emerald'
                      : 'badge-navy'
                  : isCoi
                    ? 'badge-navy'
                    : 'badge-neutral'
              }`}
            >
              <Cpu size={12} />
              {backendBadgeLabel}
            </span>

            <button
              id="btn-lang-toggle"
              type="button"
              className="btn btn-sm"
              onClick={onToggleLang}
            >
              <Globe size={14} />
              {lang === 'zh-HK' ? 'EN' : '繁'}
            </button>
          </div>
        </div>
      </header>

      <nav className="workflow-nav-bar" aria-label="Survey workflow">
        <div className="workflow-nav-inner">
          <div className="workflow-tabs">
            <button
              id="tab-setup"
              type="button"
              className={`workflow-tab ${activeTab === 'setup' ? 'is-active' : ''}`}
              onClick={() => onSelectTab('setup')}
            >
              <SlidersHorizontal size={15} />
              {t(lang, 'navSetup')}
            </button>
            <button
              id="tab-analyze"
              type="button"
              className={`workflow-tab ${activeTab === 'analyze' ? 'is-active' : ''}`}
              onClick={() => onSelectTab('analyze')}
            >
              <Activity size={15} />
              {t(lang, 'navAnalyze')}
            </button>
            <button
              id="tab-review"
              type="button"
              className={`workflow-tab ${activeTab === 'review' ? 'is-active' : ''}`}
              onClick={() => onSelectTab('review')}
            >
              <CheckSquare size={15} />
              {t(lang, 'navReview')}
              {pendingReviewCount > 0 && (
                <span className="badge badge-amber tabular">{pendingReviewCount}</span>
              )}
            </button>
            <button
              id="tab-report"
              type="button"
              className={`workflow-tab ${activeTab === 'report' ? 'is-active' : ''}`}
              onClick={() => onSelectTab('report')}
            >
              <BarChart3 size={15} />
              {t(lang, 'navReport')}
            </button>
          </div>

          <div className="privacy-note">
            <ShieldCheck size={14} />
            <span>{t(lang, 'offlinePrivacyBadge')}</span>
          </div>
        </div>
      </nav>
    </>
  )
}
