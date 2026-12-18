import fs from 'node:fs'
import path from 'node:path'
import { AutoTokenizer, SiglipTextModel } from '@huggingface/transformers'

const ROOT = path.resolve(import.meta.dirname, '..')
const OUT_FILE = path.join(ROOT, 'src', 'data', 'hkTextEmbeddings.json')
const MODEL_ID = 'onnx-community/siglip2-base-patch32-256-ONNX'

const CLASS_PROMPTS = {
  PC: [
    'a photo of a sedan car',
    'a photo of a passenger car',
    'a photo of an suv car',
    'a photo of a hatchback car',
    'a photo of the back of a car on a road',
  ],
  Taxi: [
    'a photo of a red hong kong taxi',
    'a photo of a red taxi cab with a silver roof',
    'a photo of a green hong kong taxi',
    'a bright red hong kong taxi cab with silver roof',
  ],
  PLB: [
    'a photo of a cream yellow and green roof hong kong public light bus minibus',
    'a photo of a cream yellow and red roof hong kong public light bus minibus',
    'a photo of a cream yellow toyota coaster minibus',
    'a photo of a hong kong red top minibus with red roof',
    'a photo of a hong kong green top minibus with green roof',
  ],
  LGV: [
    'a photo of a white delivery van',
    'a photo of a toyota hiace van',
    'a photo of a cargo van',
    'a photo of a panel van',
    'a photo of a small commercial van',
  ],
  MGV: [
    'a photo of a box truck',
    'a photo of a delivery lorry truck',
    'a photo of a flatbed truck carrying cargo',
    'a photo of a medium commercial truck',
  ],
  HGV: [
    'a photo of a semi trailer container truck',
    'a photo of a large tractor trailer truck',
    'a photo of a heavy dump truck or concrete mixer',
    'a photo of a long shipping container lorry',
  ],
  SB: [
    'a photo of a single deck city bus',
    'a photo of a tour coach bus',
    'a photo of a long single level bus',
  ],
  DB: [
    'a tall double-decker bus with two passenger decks',
    'a tall two-story double-decker public transit bus',
    'a double-deck transit bus with upper deck and lower deck windows',
    'a photo of a tall double decker bus with two levels',
  ],
  MC: [
    'a photo of a motorcycle with a rider',
    'a photo of a motor scooter',
    'a photo of a motorbike',
  ],
  Cycle: [
    'a photo of a bicycle with a cyclist',
    'a photo of a pedal bicycle',
  ],
  Ped: [
    'a photo of a pedestrian walking',
    'a photo of a person walking on a sidewalk',
  ],
}

function l2Normalize(vec) {
  let norm = 0
  for (let i = 0; i < vec.length; i++) norm += vec[i] * vec[i]
  norm = Math.sqrt(norm) || 1
  return Array.from(vec, (v) => Number((v / norm).toFixed(6)))
}

async function main() {
  console.log(`[generate-text-embeddings] Loading tokenizer & SigLIP2 text model (${MODEL_ID})...`)
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID)
  const textModel = await SiglipTextModel.from_pretrained(MODEL_ID, { dtype: 'int8' })

  const classes = {}
  for (const [classId, prompts] of Object.entries(CLASS_PROMPTS)) {
    const inputs = tokenizer(prompts, {
      padding: 'max_length',
      max_length: 64,
      truncation: true,
    })
    const out = await textModel(inputs)
    const pooler = out.pooler_output
    const [batch, dim] = pooler.dims
    const embeddings = []
    for (let b = 0; b < batch; b++) {
      const slice = pooler.data.slice(b * dim, (b + 1) * dim)
      embeddings.push(l2Normalize(slice))
    }
    classes[classId] = {
      prompts,
      embeddings,
    }
    console.log(`[generate-text-embeddings] Encoded ${classId}: ${batch} prompts x ${dim} dims`)
  }

  fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true })
  const payload = {
    modelId: MODEL_ID,
    encoder: 'siglip2-base-patch32-256',
    embeddingDim: 768,
    generatedAt: new Date().toISOString(),
    classes,
  }
  fs.writeFileSync(OUT_FILE, JSON.stringify(payload))
  console.log(`[generate-text-embeddings] Wrote ${OUT_FILE} (${(fs.statSync(OUT_FILE).size / 1024).toFixed(1)} KB)`)
}

main().catch((err) => {
  console.error('[generate-text-embeddings] ERROR:', err)
  process.exit(1)
})
