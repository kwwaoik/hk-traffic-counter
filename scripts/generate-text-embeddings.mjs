import fs from 'node:fs'
import path from 'node:path'
import { AutoTokenizer, SiglipTextModel } from '@huggingface/transformers'

const ROOT = path.resolve(import.meta.dirname, '..')
const OUT_FILE = path.join(ROOT, 'src', 'data', 'hkTextEmbeddings.json')
const MODEL_ID = 'onnx-community/siglip2-base-patch16-224-ONNX'

const CLASS_PROMPTS = {
  PC: [
    'a private passenger sedan car on a city road',
    'a modern private SUV car driving in urban traffic',
    'a private hatchback or saloon automobile on the street',
    'a private family passenger car without taxi roof sign',
  ],
  Taxi: [
    'a bright red Hong Kong taxi cab with a silver roof and taxi roof sign',
    'a Hong Kong urban red sedan taxi cab in street traffic',
    'a green or blue Hong Kong taxi cab with illuminated roof sign',
    'a commercial sedan taxi cab with a sign on the roof',
  ],
  PLB: [
    'a cream yellow and green roof Hong Kong public light bus minibus',
    'a cream yellow and red roof Hong Kong minibus on the road',
    'a compact 19-seat public passenger minibus on a city street',
    'a Hong Kong minibus shuttle van with destination sign in windshield',
  ],
  LGV: [
    'a commercial panel delivery van like a Toyota HiAce on the road',
    'a white commercial cargo van or light goods van in traffic',
    'a small light goods box van or pickup truck',
    'a commercial passenger-cargo van without bus stripes',
  ],
  MGV: [
    'a medium two-axle commercial box truck or delivery lorry',
    'a medium cargo freight truck with closed box body on city street',
    'a medium flatbed commercial lorry carrying goods',
    'a medium-sized goods delivery truck in traffic',
  ],
  HGV: [
    'a heavy articulated semi-trailer container truck on the road',
    'a large multi-axle heavy dump truck or concrete mixer lorry',
    'a massive heavy goods freight truck or shipping container lorry',
    'a long heavy commercial tractor-trailer truck',
  ],
  SB: [
    'a single-deck city public transit bus on an urban street',
    'a full-length single-deck coach or tour bus with large windows',
    'a single-level passenger shuttle coach driving on the road',
    'a long single-decker city bus',
  ],
  DB: [
    'a tall Hong Kong double-decker city bus with two passenger levels',
    'a tall two-story double-decker public transit bus on the street',
    'a red or champagne double-decker bus in Hong Kong traffic',
    'a double-deck transit bus with upper deck and lower deck windows',
  ],
  MC: [
    'a motorcycle or motor scooter with a rider wearing a helmet',
    'a two-wheeled delivery motorbike driving in city traffic',
    'a street motorcycle or moped on an urban road',
    'a rider on a motorbike',
  ],
  Cycle: [
    'a person riding a pedal bicycle on a street',
    'a pedal bicycle in urban traffic',
    'a cyclist on a road bicycle or mountain bike',
    'a two-wheeled pedal cycle',
  ],
  Ped: [
    'a pedestrian person walking on a sidewalk or crosswalk',
    'a person walking on foot across an urban street',
    'a pedestrian standing or walking along a city footpath',
    'a human pedestrian in street view',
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
    encoder: 'siglip2-base-patch16-224',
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
