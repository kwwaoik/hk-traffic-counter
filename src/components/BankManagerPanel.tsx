import { Download, FolderArchive, ShieldCheck, Trash2, Upload } from 'lucide-react'
import { t } from '../i18n/translations'
import type { AppLang, FingerprintExemplar, LocalCropRecord } from '../types/survey'
import { HK_CLASSES, type HkClassId } from '../types/taxonomy'

interface BankManagerPanelProps {
  lang: AppLang
  bank: FingerprintExemplar[]
  crops: LocalCropRecord[]
  onExportBank: () => void
  onImportBankFile: (file: File) => void
  onResetBank: () => void
  onExportYoloZip: () => void
  onPurgeCrops: () => void
}

export function BankManagerPanel({
  lang,
  bank,
  crops,
  onExportBank,
  onImportBankFile,
  onResetBank,
  onExportYoloZip,
  onPurgeCrops,
}: BankManagerPanelProps) {
  const counts = {} as Record<HkClassId, number>
  for (const c of HK_CLASSES) counts[c.id] = 0
  for (const ex of bank) counts[ex.classId] = (counts[ex.classId] || 0) + 1

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Team Fingerprint Bank Card */}
      <section className="surface-card">
        <div className="card-header">
          <div>
            <h3 className="card-title">{t(lang, 'bankTotalExemplars')}: {bank.length}</h3>
            <p className="card-subtitle">
              {lang === 'zh-HK'
                ? '即時學習的車輛特徵會儲存在此指紋庫，匯出給同事合併使用時完全不含車牌或人物相片'
                : 'Confirmed vehicle signatures are stored here. Team exports contain math vectors only—never photos.'}
            </p>
          </div>
          <span className="badge badge-emerald">
            <ShieldCheck size={13} />
            {t(lang, 'bankZeroPhotoBadge')}
          </span>
        </div>

        <div className="class-strip" style={{ marginBottom: 14 }}>
          {HK_CLASSES.map((c) => (
            <div key={c.id} className="class-stat-chip">
              <div className="class-stat-head">
                <span>{lang === 'zh-HK' ? c.shortZh : c.code}</span>
                <span className="class-stat-dot" style={{ background: c.color }} />
              </div>
              <span className="class-stat-val tabular">{counts[c.id] || 0}</span>
            </div>
          ))}
        </div>

        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <button
            id="btn-export-bank"
            type="button"
            className="btn btn-primary"
            onClick={onExportBank}
          >
            <Download size={15} />
            {t(lang, 'bankExportBtn')}
          </button>

          <label htmlFor="input-import-bank" className="btn btn-emerald" style={{ cursor: 'pointer' }}>
            <Upload size={15} />
            {t(lang, 'bankImportBtn')}
          </label>
          <input
            id="input-import-bank"
            type="file"
            accept=".json,.hkbank.json"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) onImportBankFile(f)
              e.target.value = ''
            }}
          />

          <button
            id="btn-reset-bank"
            type="button"
            className="btn btn-danger"
            disabled={bank.length === 0}
            onClick={onResetBank}
          >
            <Trash2 size={14} />
            {t(lang, 'bankResetBtn')}
          </button>
        </div>
      </section>

      {/* Local-Only YOLO Training Dataset Card */}
      <section className="surface-card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              {t(lang, 'yoloCropCount')}: <span className="mono">{crops.length}</span>
            </h3>
            <p className="card-subtitle">
              {lang === 'zh-HK'
                ? '原始車輛截圖只保存在本機瀏覽器中，可匯出為 YOLO 訓練集 ZIP 作日後正式微調，或隨時一鍵清空釋放空間'
                : 'Raw vehicle crops remain strictly on this machine. Export as a YOLO training ZIP or purge anytime.'}
            </p>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <button
            id="btn-export-yolo-zip"
            type="button"
            className="btn btn-primary"
            disabled={crops.length === 0}
            onClick={onExportYoloZip}
          >
            <FolderArchive size={15} />
            {t(lang, 'yoloExportBtn')}
          </button>

          <button
            id="btn-purge-crops"
            type="button"
            className="btn btn-danger"
            disabled={crops.length === 0}
            onClick={onPurgeCrops}
          >
            <Trash2 size={14} />
            {t(lang, 'yoloPurgeBtn')}
          </button>
        </div>
      </section>
    </div>
  )
}
