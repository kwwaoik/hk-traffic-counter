import JSZip from 'jszip'
import type { CountEvent, LocalCropRecord, SurveySession } from '../types/survey'
import { HK_CLASSES, type HkClassId } from '../types/taxonomy'

export async function exportYoloDatasetZip(
  session: SurveySession,
  events: CountEvent[],
  crops: LocalCropRecord[],
): Promise<Uint8Array> {
  const zip = new JSZip()
  const classIndexMap = new Map<HkClassId, number>()
  HK_CLASSES.forEach((c, idx) => classIndexMap.set(c.id, idx))

  const eventMap = new Map(events.map((e) => [e.id, e]))
  const classesTxt = HK_CLASSES.map((c) => c.code).join('\n')
  const dataYaml = [
    '# HK Traffic Vision — Local YOLO Fine-Tuning Export',
    `# Session: ${session.name}`,
    'path: .',
    'train: images/train',
    'val: images/train',
    `nc: ${HK_CLASSES.length}`,
    `names: [${HK_CLASSES.map((c) => `'${c.code}'`).join(', ')}]`,
  ].join('\n')

  zip.file('classes.txt', classesTxt)
  zip.file('data.yaml', dataYaml)

  const manifestRows = ['crop_id,event_id,class_code,class_idx,source,reviewed,clip_index,clip_time_sec']
  const imgFolder = zip.folder('images/train')
  const lblFolder = zip.folder('labels/train')

  let idx = 0
  for (const crop of crops) {
    const ev = eventMap.get(crop.eventId)
    if (ev?.deleted) continue
    const finalClassId = ev?.classId ?? crop.classId
    const clsIdx = classIndexMap.get(finalClassId) ?? 0

    const stem = `hk_${String(++idx).padStart(5, '0')}_${finalClassId}`
    imgFolder?.file(`${stem}.jpg`, crop.blob)

    // Crop-centric YOLO label (object fills ~92% of the crop with 4% context margin)
    const cx = 0.5
    const cy = 0.5
    const w = 0.92
    const h = 0.92
    lblFolder?.file(`${stem}.txt`, `${clsIdx} ${cx.toFixed(6)} ${cy.toFixed(6)} ${w.toFixed(6)} ${h.toFixed(6)}\n`)

    manifestRows.push(
      [
        crop.id,
        crop.eventId,
        finalClassId,
        clsIdx,
        ev?.source ?? 'ai',
        ev?.reviewed ? 'true' : 'false',
        crop.clipIndex,
        crop.clipTimeSec.toFixed(2),
      ].join(','),
    )
  }

  zip.file('manifest.csv', manifestRows.join('\n'))
  return zip.generateAsync({ type: 'uint8array' })
}
