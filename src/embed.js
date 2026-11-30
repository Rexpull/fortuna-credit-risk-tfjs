import { readFileSync, writeFileSync } from 'node:fs'
import * as tf from '@tensorflow/tfjs'
import { CONFIG } from './config.js'
import { loadLabeled, loadNewOrders, neighborDefaultRate, pool } from './db.js'
import { encodeRow, inKnownRegion } from './features.js'
import { bestCutoff } from './metrics.js'
import { loadModel } from './model.js'

// Embeddings + pgvector: the MLP's second hidden layer (16 neurons) becomes a vector per client.
// Similar clients end up close together, so "how did the nearest clients pay?" is a risk estimate
// of its own (and an explanation the analyst can read). Run after npm run train.

const readJson = name => JSON.parse(readFileSync(new URL(name, CONFIG.artifactsDir), 'utf8'))
const { stats } = readJson('preprocess.json')
const split = readJson('split.json')

const mlp = await loadModel(new URL('mlp/', CONFIG.artifactsDir))
const embedder = tf.model({ inputs: mlp.inputs, outputs: mlp.layers[1].output })
const embed = rows => tf.tidy(() => embedder.predict(tf.tensor2d(rows.map(r => encodeRow(r, stats)))).arraySync())

const labeled = await loadLabeled()
const newOrders = await loadNewOrders()
const splitOf = new Map(Object.entries(split).flatMap(([name, ids]) => ids.map(id => [id, name])))
const rows = [...labeled, ...newOrders]
const vectors = embed(rows)

const client = await pool.connect()
try {
    await client.query('BEGIN')
    await client.query('TRUNCATE ml.client_vectors')
    for (let i = 0; i < rows.length; i += 500) {
        const batch = rows.slice(i, i + 500)
        const values = []
        const marks = batch.map((r, j) => {
            values.push(r.id_pedido, splitOf.get(r.id_pedido) ?? 'novo', r.outcome, `[${vectors[i + j].join(',')}]`)
            return `($${j * 4 + 1}, $${j * 4 + 2}, $${j * 4 + 3}, $${j * 4 + 4}::vector)`
        })
        await client.query(`INSERT INTO ml.client_vectors (id_pedido, split, outcome, embedding) VALUES ${marks.join(',')}`, values)
    }
    // Index built after the load: one HNSW build is faster than updating it row by row
    await client.query('DROP INDEX IF EXISTS ml.client_vectors_hnsw')
    await client.query('CREATE INDEX client_vectors_hnsw ON ml.client_vectors USING hnsw (embedding vector_l2_ops)')
    await client.query('COMMIT')
} catch (err) {
    await client.query('ROLLBACK')
    throw err
} finally {
    client.release()
}
const dead = vectors.filter(v => v.every(x => x === 0)).length
console.log(`Stored ${rows.length} client vectors (16 dims) in ml.client_vectors, HNSW index on L2 distance`)
if (dead) console.log(`  ${dead} vectors are all zeros (every ReLU off)`)

// Decision by neighborhood: approve when the default rate of the k nearest TRAINING loans is below
// a cutoff. k and the cutoff are chosen on validation, like every other policy here.
const validation = split.validation.map(id => labeled.find(r => r.id_pedido === id))
const known = r => inKnownRegion(r, stats)
const grid = Array.from({ length: 60 }, (_, i) => Number((0.005 * (i + 1)).toFixed(3)))
let best = { profit: -Infinity }
for (const k of [25, 50, 100]) {
    const rate = await neighborDefaultRate('validation', ['train'], k)
    const r = bestCutoff(validation, validation.map(v => rate.get(v.id_pedido)), grid, CONFIG.payoff, known)
    console.log(`  k = ${String(k).padEnd(3)} best cutoff ${String(r.cutoff).padEnd(5)} validation profit R$ ${Math.round(r.profit).toLocaleString('en-US')}`)
    if (r.profit > best.profit) best = { k, cutoff: r.cutoff, profit: r.profit }
}
await pool.end()

writeFileSync(new URL('knn.json', CONFIG.artifactsDir), JSON.stringify({ ...best, dims: 16, distance: 'l2' }, null, 2) + '\n')
console.log(`Neighbors policy: k = ${best.k}, approve if neighbor default rate < ${best.cutoff} (saved artifacts/knn.json)`)
