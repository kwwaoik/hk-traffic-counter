import { CheckCircle2, Download, HardDriveUpload, RefreshCw, Trash2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { t } from '../i18n/translations'
import {
  REQUIRED_MODELS,
  clearAllModelCaches,
  getModelCacheStatus,
  importLocalModelFile,
  loadModelBuffer,
  type ModelStatusEntry,
} from '../storage/modelLoader'
import type { AppLang } from '../types/survey'

interface ModelManagerModalProps {
  lang: AppLang
  open: boolean
  onClose: () => void
  onStatusChanged: () => void
}

export function ModelManagerModal({
  lang,
  open,
  onClose,
  onStatusChanged,
}: ModelManagerModalProps) {
  const [statuses, setStatuses] = useState<ModelStatusEntry[]>([])
  const [busyMsg, setBusyMsg] = useState<string>('')
  const [errorMsg, setErrorMsg] = useState<string>('')

  const refresh = async () => {
    const list = await getModelCacheStatus()
    setStatuses(list)
  }

  useEffect(() => {
    if (!open) return
    let active = true
    getModelCacheStatus().then((list) => {
      if (active) {
        setErrorMsg('')
        setStatuses(list)
      }
    })
    return () => {
      active = false
    }
  }, [open])

  if (!open) return null

  const handlePrecacheDefaults = async () => {
    setErrorMsg('')
    const baseUrl = new URL('./', window.location.href).href
    try {
      for (const m of REQUIRED_MODELS.filter((x) => x.requiredByDefault)) {
        setBusyMsg(
          `${lang === 'zh-HK' ? '正在下載並快取' : 'Downloading & caching'} ${m.file}...`,
        )
        await loadModelBuffer(m.file, baseUrl, (loaded, total) => {
          const pct = total > 0 ? Math.round((loaded / total) * 100) : 0
          setBusyMsg(`${m.file}: ${pct}% (${(loaded / 1e6).toFixed(1)} MB)`)
        })
      }
      setBusyMsg('')
      await refresh()
      onStatusChanged()
    } catch (err) {
      setBusyMsg('')
      setErrorMsg(err instanceof Error ? err.message : String(err))
    }
  }

  const handleImportFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return
    setErrorMsg('')
    try {
      for (const file of Array.from(files)) {
        setBusyMsg(`${lang === 'zh-HK' ? '匯入中' : 'Importing'} ${file.name}...`)
        await importLocalModelFile(file)
      }
      setBusyMsg('')
      await refresh()
      onStatusChanged()
    } catch (err) {
      setBusyMsg('')
      setErrorMsg(err instanceof Error ? err.message : String(err))
    }
  }

  const handleClear = async () => {
    await clearAllModelCaches()
    await refresh()
    onStatusChanged()
  }

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="model-modal-title">
      <div className="modal-panel">
        <div className="card-header">
          <h2 id="model-modal-title" className="card-title">
            {t(lang, 'modelModalTitle')}
          </h2>
          <button
            id="btn-close-model-modal"
            type="button"
            className="btn btn-sm"
            onClick={onClose}
            aria-label="Close"
          >
            <X size={15} />
          </button>
        </div>

        <p className="card-subtitle" style={{ marginBottom: 14 }}>
          {t(lang, 'modelModalDesc')}
        </p>

        {errorMsg && (
          <div className="notice-banner notice-red" style={{ marginBottom: 12 }}>
            <span>{errorMsg}</span>
          </div>
        )}

        {busyMsg && (
          <div className="notice-banner notice-amber" style={{ marginBottom: 12 }}>
            <span>{busyMsg}</span>
          </div>
        )}

        <div className="table-wrap" style={{ marginBottom: 16 }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>{lang === 'zh-HK' ? '模型檔案' : 'Model File'}</th>
                <th>{lang === 'zh-HK' ? '用途' : 'Purpose'}</th>
                <th className="num">{lang === 'zh-HK' ? '大小' : 'Size'}</th>
                <th>{lang === 'zh-HK' ? '本機狀態' : 'Local Status'}</th>
              </tr>
            </thead>
            <tbody>
              {REQUIRED_MODELS.map((m) => {
                const st = statuses.find((s) => s.file === m.file)
                return (
                  <tr key={m.file}>
                    <td className="mono">{m.file}</td>
                    <td>{lang === 'zh-HK' ? m.labelZh : m.labelEn}</td>
                    <td className="num">
                      {st?.sizeBytes
                        ? `${(st.sizeBytes / 1e6).toFixed(1)} MB`
                        : `~${m.approxMb} MB`}
                    </td>
                    <td>
                      {st?.source === 'local-import' ? (
                        <span className="badge badge-emerald">
                          <CheckCircle2 size={12} />
                          {lang === 'zh-HK' ? '本機離線匯入' : 'Local Imported'}
                        </span>
                      ) : st?.source === 'cache-api' ? (
                        <span className="badge badge-navy">
                          <CheckCircle2 size={12} />
                          {lang === 'zh-HK' ? '瀏覽器已快取' : 'Cached Offline'}
                        </span>
                      ) : (
                        <span className="badge badge-neutral">
                          {lang === 'zh-HK' ? '尚未下載' : 'Not Cached'}
                        </span>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <button
            id="btn-precache-models"
            type="button"
            className="btn btn-primary"
            disabled={Boolean(busyMsg)}
            onClick={handlePrecacheDefaults}
          >
            <Download size={15} />
            {lang === 'zh-HK' ? '下載並快取預設模型 (約 105MB)' : 'Pre-download Default Models (~105MB)'}
          </button>

          <label htmlFor="input-import-onnx" className="btn btn-emerald" style={{ cursor: 'pointer' }}>
            <HardDriveUpload size={15} />
            {t(lang, 'modelImportBtn')}
          </label>
          <input
            id="input-import-onnx"
            type="file"
            multiple
            accept=".onnx"
            style={{ display: 'none' }}
            onChange={(e) => handleImportFiles(e.target.files)}
          />

          <button
            id="btn-refresh-model-status"
            type="button"
            className="btn"
            onClick={refresh}
          >
            <RefreshCw size={14} />
          </button>

          <button
            id="btn-clear-model-cache"
            type="button"
            className="btn btn-danger"
            onClick={handleClear}
          >
            <Trash2 size={14} />
            {t(lang, 'modelClearCacheBtn')}
          </button>
        </div>

        <div
          style={{
            marginTop: 14,
            padding: 10,
            background: 'var(--bg-canvas)',
            borderRadius: 6,
            fontSize: 12,
            color: 'var(--ink-secondary)',
          }}
        >
          <strong>{lang === 'zh-HK' ? '公司防火牆離線貼士：' : 'Corporate Firewall Tip:'}</strong>{' '}
          {lang === 'zh-HK'
            ? '若公司電腦無法連線下載，可在屋企打開本網頁按「下載並快取」或直接從網站 ./models/ 下載 yolov10n.onnx 與 siglip2_p32_vision.onnx，複製到手指後在此按「手動選擇本機 .onnx 模型檔匯入」即可。'
            : 'If blocked on a corporate network, save yolov10n.onnx and siglip2_p32_vision.onnx from another machine and import them here.'}
        </div>
      </div>
    </div>
  )
}
