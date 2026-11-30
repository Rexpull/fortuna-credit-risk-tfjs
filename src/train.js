import { mkdirSync, writeFileSync } from 'node:fs'
import { CONFIG } from './config.js'
import { loadLabeled, pool } from './db.js'
import { NUMERIC, encodeRow, featureNames, fitStats, inKnownRegion } from './features.js'
import { bestCutoff, tuneCutoff } from './metrics.js'
import { offerFraction, riskByAmount } from './counteroffer.js'
import { buildLogistic, buildMlp, fitWithEarlyStopping, predict, saveModel } from './model.js'
import { stratifiedSplit } from './split.js'

const writeJson = (url, data) => writeFileSync(url, JSON.stringify(data, null, 2) + '\n')

const rows = await loadLabeled()
await pool.end()

const split = stratifiedSplit(rows, CONFIG.split, CONFIG.seed)
const badRate = set => (set.filter(r => r.outcome === 'bad').length / set.length).toFixed(3)
console.log(`Labeled contracts: ${rows.length}`)
for (const [name, set] of Object.entries(split)) console.log(`  ${name.padEnd(10)} ${set.length} rows, bad rate ${badRate(set)}`)

// Normalization numbers come from the training rows only
const stats = fitStats(split.train)
const encode = set => ({
    x: set.map(r => encodeRow(r, stats)),
    y: set.map(r => (r.outcome === 'bad' ? 1 : 0)),
})
const train = encode(split.train)
const validation = encode(split.validation)
const inputDim = featureNames().length
console.log(`Features: ${inputDim} (${NUMERIC.length} numeric, ${inputDim - NUMERIC.length} one-hot; full list in artifacts/preprocess.json)`)

mkdirSync(CONFIG.artifactsDir, { recursive: true })
mkdirSync(CONFIG.resultsDir, { recursive: true })

const histories = {}
const models = {}
for (const [name, build, params] of [
    ['logistic', buildLogistic, CONFIG.logistic],
    ['mlp', buildMlp, CONFIG.mlp],
]) {
    console.log(`\nTraining ${name}...`)
    const model = build(inputDim, params, CONFIG.seed)
    const result = await fitWithEarlyStopping(model, train, validation, params, CONFIG.seed)
    const last = result.history.at(-1)
    console.log(`  stopped at epoch ${last.epoch}, best epoch ${result.bestEpoch}, best val loss ${result.bestValLoss.toFixed(4)}`)
    histories[name] = result
    models[name] = model
    await saveModel(model, new URL(`${name}/`, CONFIG.artifactsDir))
}

// Cutoffs are chosen on the validation set by profit; the test set stays untouched until evaluate.js
const cutoffGrid = Array.from({ length: 120 }, (_, i) => Number((0.005 * (i + 1)).toFixed(3)))
const known = r => inKnownRegion(r, stats)
const cutoffs = {}
for (const name of Object.keys(models)) {
    const p = predict(models[name], validation.x)
    cutoffs[name] = bestCutoff(split.validation, p, cutoffGrid, CONFIG.payoff, known)
    // Same model with counteroffer: its own cutoff, also chosen on validation
    const risks = riskByAmount(models[name], split.validation, stats)
    cutoffs[`${name}Offer`] = tuneCutoff(split.validation, cutoffGrid,
        cutoff => (r, i) => known(r) && offerFraction(risks[i], cutoff) * r.valor_credito, CONFIG.payoff)
}
// Dumb baseline: one tuned cutoff on the bureau score (risk = -score)
const scoreGrid = Array.from({ length: 81 }, (_, i) => -(400 + 5 * i))
const scoreBest = bestCutoff(split.validation, split.validation.map(r => -r.score), scoreGrid, CONFIG.payoff)
cutoffs.score = { minScoreExclusive: -scoreBest.cutoff, profit: scoreBest.profit }

// Share of late payers among non-defaults, used to turn p(default) into an expected profit
const good = split.train.filter(r => r.outcome !== 'bad')
const lateShare = good.filter(r => r.outcome === 'late').length / good.length

console.log('\nCutoffs chosen on validation (max profit):')
for (const [name, c] of Object.entries(cutoffs)) {
    const rule = c.cutoff !== undefined ? `p(default) < ${c.cutoff}` : `score > ${c.minScoreExclusive}`
    console.log(`  ${name.padEnd(14)} ${rule.padEnd(19)} validation profit R$ ${Math.round(c.profit).toLocaleString('en-US')}`)
}

writeJson(new URL('preprocess.json', CONFIG.artifactsDir), { featureNames: featureNames(), stats })
writeJson(new URL('split.json', CONFIG.artifactsDir), Object.fromEntries(
    Object.entries(split).map(([name, set]) => [name, set.map(r => r.id_pedido)])))
writeJson(new URL('policy.json', CONFIG.artifactsDir), { cutoffs, lateShare, payoff: CONFIG.payoff })
writeJson(new URL('history.json', CONFIG.resultsDir), Object.fromEntries(
    Object.entries(histories).map(([name, h]) => [name, { bestEpoch: h.bestEpoch, epochs: h.history }])))
console.log('\nSaved artifacts/ and results/history.json')
