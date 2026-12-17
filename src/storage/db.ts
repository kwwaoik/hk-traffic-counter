import type {
  CameraPreset,
  CountEvent,
  FingerprintExemplar,
  LocalCropRecord,
  SurveySession,
  TrajectoryFrameSample,
} from '../types/survey'

const DB_NAME = 'hk-traffic-vision-db'
const DB_VERSION = 1

export interface LocalModelRecord {
  name: string
  buffer: ArrayBuffer
  sizeBytes: number
  updatedAt: number
}

let dbPromise: Promise<IDBDatabase> | null = null

export function openAppDb(): Promise<IDBDatabase> {
  if (dbPromise) return dbPromise
  dbPromise = new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION)
    req.onupgradeneeded = () => {
      const db = req.result
      if (!db.objectStoreNames.contains('sessions')) {
        db.createObjectStore('sessions', { keyPath: 'id' })
      }
      if (!db.objectStoreNames.contains('events')) {
        const store = db.createObjectStore('events', { keyPath: 'id' })
        store.createIndex('by_session', 'sessionId', { unique: false })
      }
      if (!db.objectStoreNames.contains('crops')) {
        const store = db.createObjectStore('crops', { keyPath: 'id' })
        store.createIndex('by_session', 'sessionId', { unique: false })
      }
      if (!db.objectStoreNames.contains('trajectories')) {
        const store = db.createObjectStore('trajectories', { keyPath: 'id' })
        store.createIndex('by_session', 'sessionId', { unique: false })
      }
      if (!db.objectStoreNames.contains('fingerprintBank')) {
        db.createObjectStore('fingerprintBank', { keyPath: 'id' })
      }
      if (!db.objectStoreNames.contains('cameraPresets')) {
        db.createObjectStore('cameraPresets', { keyPath: 'id' })
      }
      if (!db.objectStoreNames.contains('localModels')) {
        db.createObjectStore('localModels', { keyPath: 'name' })
      }
    }
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error)
  })
  return dbPromise
}

function reqToPromise<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error)
  })
}

function txDone(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve()
    tx.onerror = () => reject(tx.error)
    tx.onabort = () => reject(tx.error)
  })
}

// --- Sessions ---
export async function listSessions(): Promise<SurveySession[]> {
  const db = await openAppDb()
  const tx = db.transaction('sessions', 'readonly')
  const all = await reqToPromise(tx.objectStore('sessions').getAll() as IDBRequest<SurveySession[]>)
  return all.sort((a, b) => b.updatedAt - a.updatedAt)
}

export async function saveSession(session: SurveySession): Promise<void> {
  const db = await openAppDb()
  const tx = db.transaction('sessions', 'readwrite')
  tx.objectStore('sessions').put(session)
  await txDone(tx)
}

export async function deleteSessionAllData(sessionId: string): Promise<void> {
  const db = await openAppDb()
  const tx = db.transaction(['sessions', 'events', 'crops', 'trajectories'], 'readwrite')
  tx.objectStore('sessions').delete(sessionId)

  for (const storeName of ['events', 'crops', 'trajectories'] as const) {
    const idx = tx.objectStore(storeName).index('by_session')
    const keys = await reqToPromise(idx.getAllKeys(sessionId))
    for (const k of keys) {
      tx.objectStore(storeName).delete(k)
    }
  }
  await txDone(tx)
}

// --- Events ---
export async function getEventsBySession(sessionId: string): Promise<CountEvent[]> {
  const db = await openAppDb()
  const tx = db.transaction('events', 'readonly')
  const idx = tx.objectStore('events').index('by_session')
  const items = await reqToPromise(idx.getAll(sessionId) as IDBRequest<CountEvent[]>)
  return items.sort((a, b) => a.stitchedTimeSec - b.stitchedTimeSec)
}

export async function putEvents(events: CountEvent[]): Promise<void> {
  if (events.length === 0) return
  const db = await openAppDb()
  const tx = db.transaction('events', 'readwrite')
  const store = tx.objectStore('events')
  for (const ev of events) {
    store.put(ev)
  }
  await txDone(tx)
}

export async function clearSessionEventsAndTrajectories(sessionId: string): Promise<void> {
  const db = await openAppDb()
  const tx = db.transaction(['events', 'crops', 'trajectories'], 'readwrite')
  for (const storeName of ['events', 'crops', 'trajectories'] as const) {
    const idx = tx.objectStore(storeName).index('by_session')
    const keys = await reqToPromise(idx.getAllKeys(sessionId))
    for (const k of keys) {
      tx.objectStore(storeName).delete(k)
    }
  }
  await txDone(tx)
}

// --- Local Crops (strictly local, never included in team bank export) ---
export async function getCropsBySession(sessionId: string): Promise<LocalCropRecord[]> {
  const db = await openAppDb()
  const tx = db.transaction('crops', 'readonly')
  const idx = tx.objectStore('crops').index('by_session')
  return reqToPromise(idx.getAll(sessionId) as IDBRequest<LocalCropRecord[]>)
}

export async function putCrops(crops: LocalCropRecord[]): Promise<void> {
  if (crops.length === 0) return
  const db = await openAppDb()
  const tx = db.transaction('crops', 'readwrite')
  const store = tx.objectStore('crops')
  for (const c of crops) {
    store.put(c)
  }
  await txDone(tx)
}

export async function purgeCropsBySession(sessionId: string): Promise<number> {
  const db = await openAppDb()
  const tx = db.transaction('crops', 'readwrite')
  const idx = tx.objectStore('crops').index('by_session')
  const keys = await reqToPromise(idx.getAllKeys(sessionId))
  for (const k of keys) {
    tx.objectStore('crops').delete(k)
  }
  await txDone(tx)
  return keys.length
}

// --- Trajectories for video overlay replay ---
export async function getTrajectoriesBySession(sessionId: string): Promise<TrajectoryFrameSample[]> {
  const db = await openAppDb()
  const tx = db.transaction('trajectories', 'readonly')
  const idx = tx.objectStore('trajectories').index('by_session')
  const list = await reqToPromise(idx.getAll(sessionId) as IDBRequest<TrajectoryFrameSample[]>)
  return list.sort((a, b) => a.clipIndex - b.clipIndex || a.clipTimeSec - b.clipTimeSec)
}

export async function putTrajectories(samples: TrajectoryFrameSample[]): Promise<void> {
  if (samples.length === 0) return
  const db = await openAppDb()
  const tx = db.transaction('trajectories', 'readwrite')
  const store = tx.objectStore('trajectories')
  for (const s of samples) {
    store.put(s)
  }
  await txDone(tx)
}

// --- Fingerprint Bank (pure math vectors only, zero photos) ---
export async function listBankExemplars(): Promise<FingerprintExemplar[]> {
  const db = await openAppDb()
  const tx = db.transaction('fingerprintBank', 'readonly')
  return reqToPromise(tx.objectStore('fingerprintBank').getAll() as IDBRequest<FingerprintExemplar[]>)
}

export async function putBankExemplars(items: FingerprintExemplar[]): Promise<void> {
  if (items.length === 0) return
  const db = await openAppDb()
  const tx = db.transaction('fingerprintBank', 'readwrite')
  const store = tx.objectStore('fingerprintBank')
  for (const item of items) {
    store.put(item)
  }
  await txDone(tx)
}

export async function clearBankExemplars(): Promise<void> {
  const db = await openAppDb()
  const tx = db.transaction('fingerprintBank', 'readwrite')
  tx.objectStore('fingerprintBank').clear()
  await txDone(tx)
}

// --- Camera Presets ---
export async function listCameraPresets(): Promise<CameraPreset[]> {
  const db = await openAppDb()
  const tx = db.transaction('cameraPresets', 'readonly')
  const all = await reqToPromise(tx.objectStore('cameraPresets').getAll() as IDBRequest<CameraPreset[]>)
  return all.sort((a, b) => b.createdAt - a.createdAt)
}

export async function saveCameraPreset(preset: CameraPreset): Promise<void> {
  const db = await openAppDb()
  const tx = db.transaction('cameraPresets', 'readwrite')
  tx.objectStore('cameraPresets').put(preset)
  await txDone(tx)
}

export async function deleteCameraPreset(id: string): Promise<void> {
  const db = await openAppDb()
  const tx = db.transaction('cameraPresets', 'readwrite')
  tx.objectStore('cameraPresets').delete(id)
  await txDone(tx)
}

// --- Local Imported ONNX Models (Corporate Firewall Offline Fallback) ---
export async function getLocalModel(name: string): Promise<LocalModelRecord | undefined> {
  const db = await openAppDb()
  const tx = db.transaction('localModels', 'readonly')
  return reqToPromise(tx.objectStore('localModels').get(name) as IDBRequest<LocalModelRecord | undefined>)
}

export async function listLocalModels(): Promise<Array<Omit<LocalModelRecord, 'buffer'>>> {
  const db = await openAppDb()
  const tx = db.transaction('localModels', 'readonly')
  const all = await reqToPromise(tx.objectStore('localModels').getAll() as IDBRequest<LocalModelRecord[]>)
  return all.map(({ name, sizeBytes, updatedAt }) => ({ name, sizeBytes, updatedAt }))
}

export async function saveLocalModel(record: LocalModelRecord): Promise<void> {
  const db = await openAppDb()
  const tx = db.transaction('localModels', 'readwrite')
  tx.objectStore('localModels').put(record)
  await txDone(tx)
}

export async function clearLocalModels(): Promise<void> {
  const db = await openAppDb()
  const tx = db.transaction('localModels', 'readwrite')
  tx.objectStore('localModels').clear()
  await txDone(tx)
}
