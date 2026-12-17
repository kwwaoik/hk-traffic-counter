export type HkClassId =
  | 'PC'
  | 'Taxi'
  | 'PLB'
  | 'LGV'
  | 'MGV'
  | 'HGV'
  | 'SB'
  | 'DB'
  | 'MC'
  | 'Cycle'
  | 'Ped'

export type YoloCoarseClass =
  | 'person'
  | 'bicycle'
  | 'car'
  | 'motorcycle'
  | 'bus'
  | 'truck'

export interface HkClassMeta {
  id: HkClassId
  code: string
  nameZh: string
  nameEn: string
  shortZh: string
  isVehicle: boolean
  defaultPcu: number
  color: string
  bgTint: string
  compatibleYolo: YoloCoarseClass[]
  /** Soft prior boost for primary YOLO matches */
  primaryYolo: YoloCoarseClass[]
  /** Typical bounding box aspect ratio (height / width) range for mild tie-breaking */
  typicalAspectRange: [number, number]
}

export const HK_CLASSES: readonly HkClassMeta[] = [
  {
    id: 'PC',
    code: 'PC',
    nameZh: '私家車',
    nameEn: 'Private Car',
    shortZh: '私家車',
    isVehicle: true,
    defaultPcu: 1.0,
    color: '#1D4ED8',
    bgTint: '#EFF6FF',
    compatibleYolo: ['car', 'truck'],
    primaryYolo: ['car'],
    typicalAspectRange: [0.45, 0.95],
  },
  {
    id: 'Taxi',
    code: 'Taxi',
    nameZh: '的士',
    nameEn: 'Taxi',
    shortZh: '的士',
    isVehicle: true,
    defaultPcu: 1.0,
    color: '#C83E37',
    bgTint: '#FEF2F2',
    compatibleYolo: ['car'],
    primaryYolo: ['car'],
    typicalAspectRange: [0.45, 0.9],
  },
  {
    id: 'PLB',
    code: 'PLB',
    nameZh: '公共小巴',
    nameEn: 'Public Light Bus',
    shortZh: '小巴',
    isVehicle: true,
    defaultPcu: 1.5,
    color: '#0F766E',
    bgTint: '#F0FDFA',
    compatibleYolo: ['bus', 'car', 'truck'],
    primaryYolo: ['bus', 'car'],
    typicalAspectRange: [0.55, 1.05],
  },
  {
    id: 'LGV',
    code: 'LGV',
    nameZh: '輕型貨車 / Van',
    nameEn: 'Light Goods Vehicle',
    shortZh: '輕貨',
    isVehicle: true,
    defaultPcu: 1.5,
    color: '#0369A1',
    bgTint: '#F0F9FF',
    compatibleYolo: ['car', 'truck', 'bus'],
    primaryYolo: ['car', 'truck'],
    typicalAspectRange: [0.55, 1.05],
  },
  {
    id: 'MGV',
    code: 'MGV',
    nameZh: '中型貨車',
    nameEn: 'Medium Goods Vehicle',
    shortZh: '中貨',
    isVehicle: true,
    defaultPcu: 2.0,
    color: '#B45309',
    bgTint: '#FFFBEB',
    compatibleYolo: ['truck', 'bus'],
    primaryYolo: ['truck'],
    typicalAspectRange: [0.6, 1.25],
  },
  {
    id: 'HGV',
    code: 'HGV',
    nameZh: '重型貨車',
    nameEn: 'Heavy Goods Vehicle',
    shortZh: '重貨',
    isVehicle: true,
    defaultPcu: 2.5,
    color: '#7C2D12',
    bgTint: '#FFF7ED',
    compatibleYolo: ['truck', 'bus'],
    primaryYolo: ['truck'],
    typicalAspectRange: [0.65, 1.35],
  },
  {
    id: 'SB',
    code: 'SB',
    nameZh: '單層巴士',
    nameEn: 'Single-Deck Bus',
    shortZh: '單層巴',
    isVehicle: true,
    defaultPcu: 2.0,
    color: '#047857',
    bgTint: '#ECFDF5',
    compatibleYolo: ['bus', 'truck'],
    primaryYolo: ['bus'],
    typicalAspectRange: [0.45, 0.95],
  },
  {
    id: 'DB',
    code: 'DB',
    nameZh: '雙層巴士',
    nameEn: 'Double-Deck Bus',
    shortZh: '雙層巴',
    isVehicle: true,
    defaultPcu: 2.0,
    color: '#D97706',
    bgTint: '#FEF3C7',
    compatibleYolo: ['bus', 'truck'],
    primaryYolo: ['bus'],
    typicalAspectRange: [0.8, 1.65],
  },
  {
    id: 'MC',
    code: 'MC',
    nameZh: '電單車',
    nameEn: 'Motorcycle',
    shortZh: '電單車',
    isVehicle: true,
    defaultPcu: 0.4,
    color: '#4338CA',
    bgTint: '#EEF2FF',
    compatibleYolo: ['motorcycle', 'bicycle'],
    primaryYolo: ['motorcycle'],
    typicalAspectRange: [0.75, 1.6],
  },
  {
    id: 'Cycle',
    code: 'Cycle',
    nameZh: '單車',
    nameEn: 'Bicycle',
    shortZh: '單車',
    isVehicle: true,
    defaultPcu: 0.5,
    color: '#0D9488',
    bgTint: '#F0FDFA',
    compatibleYolo: ['bicycle', 'motorcycle'],
    primaryYolo: ['bicycle'],
    typicalAspectRange: [0.75, 1.6],
  },
  {
    id: 'Ped',
    code: 'Ped',
    nameZh: '行人',
    nameEn: 'Pedestrian',
    shortZh: '行人',
    isVehicle: false,
    defaultPcu: 0.0,
    color: '#475569',
    bgTint: '#F1F5F9',
    compatibleYolo: ['person'],
    primaryYolo: ['person'],
    typicalAspectRange: [1.3, 3.8],
  },
] as const

export const HK_CLASS_MAP: Record<HkClassId, HkClassMeta> = Object.fromEntries(
  HK_CLASSES.map((c) => [c.id, c]),
) as Record<HkClassId, HkClassMeta>

export const HK_VEHICLE_CLASSES: readonly HkClassMeta[] = HK_CLASSES.filter(
  (c) => c.isVehicle,
)

export const DEFAULT_PCU_FACTORS: Record<HkClassId, number> = Object.fromEntries(
  HK_CLASSES.map((c) => [c.id, c.defaultPcu]),
) as Record<HkClassId, number>

/** COCO class IDs in YOLOv10 corresponding to traffic entities */
export const COCO_TRAFFIC_ID_MAP: Record<number, YoloCoarseClass> = {
  0: 'person',
  1: 'bicycle',
  2: 'car',
  3: 'motorcycle',
  5: 'bus',
  7: 'truck',
}

export function formatClassLabel(
  classId: HkClassId,
  mode: 'zh' | 'en' | 'bilingual',
): string {
  const meta = HK_CLASS_MAP[classId]
  if (mode === 'en') return meta.code
  if (mode === 'zh') return meta.nameZh
  return `${meta.nameZh} (${meta.code})`
}
