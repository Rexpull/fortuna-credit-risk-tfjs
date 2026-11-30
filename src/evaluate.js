import { readFileSync, writeFileSync } from 'node:fs'
import { CONFIG } from './config.js'
import { loadLabeled, neighborDefaultRate, pool } from './db.js'
import { encodeRow, inKnownRegion } from './features.js'
import { accuracy, auc, ks, policyResult } from './metrics.js'
import { loadModel, predict } from './model.js'
import { offerFraction, riskByAmount } from './counteroffer.js'

const readJson = name => JSON.parse(readFileSync(new URL(name, CONFIG.artifactsDir), 'utf8'))
const { stats } = readJson('preprocess.json')
const split = readJson('split.json')
const { cutoffs } = readJson('policy.json')
const knn = readJson('knn.json')

const rows = await loadLabeled()
// Neighbors from pgvector: for each test loan, the k nearest TRAINING loans (src/embed.js)
const neighborRate = await neighborDefaultRate('test', ['train'], knn.k)
await pool.end()
const byId = new Map(rows.map(r => [r.id_pedido, r]))
const test = split.test.map(id => byId.get(id))
const labels = test.map(r => (r.outcome === 'bad' ? 1 : 0))
const x = test.map(r => encodeRow(r, stats))

const models = {
    logistic: await loadModel(new URL('logistic/', CONFIG.artifactsDir)),
    mlp: await loadModel(new URL('mlp/', CONFIG.artifactsDir)),
}
const p = { logistic: predict(models.logistic, x), mlp: predict(models.mlp, x) }
const known = r => inKnownRegion(r, stats)

const policies = {
    'Current rule (score > 600, income > 2000, no restrictions)': { short: 'Current rule', approve: r => r.atual_aprova },
    'Approve everyone (what history approved)': { short: 'Approve all (history)', approve: () => true },
    [`Dumb baseline: bureau score > ${cutoffs.score.minScoreExclusive}`]: {
        short: `Score > ${cutoffs.score.minScoreExclusive}`,
        approve: r => r.score > cutoffs.score.minScoreExclusive, risk: test.map(r => -r.score),
    },
    [`Logistic regression (1 neuron), p < ${cutoffs.logistic.cutoff}`]: {
        short: 'Logistic (1 neuron)',
        approve: (r, i) => known(r) && p.logistic[i] < cutoffs.logistic.cutoff, risk: p.logistic,
    },
    [`MLP 32-16-1, p < ${cutoffs.mlp.cutoff}`]: {
        short: 'MLP 32-16-1',
        approve: (r, i) => known(r) && p.mlp[i] < cutoffs.mlp.cutoff, risk: p.mlp,
    },
}
// Counteroffer: lend the largest share (100/75/50/25%) whose predicted risk is below the cutoff
for (const [name, label] of [['logistic', 'Logistic + offer'], ['mlp', 'MLP + offer']]) {
    const risks = riskByAmount(models[name], test, stats)
    const cutoff = cutoffs[`${name}Offer`].cutoff
    policies[`${label}, p < ${cutoff}`] = {
        short: label,
        approve: (r, i) => known(r) && offerFraction(risks[i], cutoff) * r.valor_credito, risk: p[name],
    }
}

// Decision by neighborhood: default rate of the k nearest training loans, cutoff from validation
const pKnn = test.map(r => neighborRate.get(r.id_pedido))
policies[`Neighbors k=${knn.k} (pgvector), rate < ${knn.cutoff}`] = {
    short: `Neighbors (k=${knn.k})`,
    approve: (r, i) => known(r) && pKnn[i] < knn.cutoff, risk: pKnn,
}

const current = policyResult(test, policies[Object.keys(policies)[0]].approve, CONFIG.payoff)
const brl = v => Math.round(v).toLocaleString('en-US')
const table = Object.entries(policies).map(([name, { short, approve, risk }]) => {
    const r = policyResult(test, approve, CONFIG.payoff)
    return {
        policy: name,
        short,
        auc: risk ? auc(labels, risk) : null,
        ks: risk ? ks(labels, risk) : null,
        approved: r.approved,
        approvedAmount: r.approvedAmount,
        reduced: r.reduced,
        defaults: r.bads,
        defaultRate: r.badRate,
        profit: r.profit,
        gainVsCurrent: r.profit - current.profit,
    }
})

console.log(`Test set: ${test.length} loans never seen in training, ${labels.filter(Boolean).length} defaults (90+ days late)\n`)
// Compact table (fits next to a chart in the README demo)
const cols = [
    ['policy', 21, t => t.short], ['AUC', 6, t => t.auc?.toFixed(3) ?? '-'], ['approved', 9, t => t.approved],
    ['reduced', 8, t => t.reduced], ['defaults', 11, t => `${t.defaults} (${(t.defaultRate * 100).toFixed(1)}%)`],
    ['profit R$', 10, t => brl(t.profit)], ['vs rule R$', 11, t => (t.gainVsCurrent > 0 ? '+' : '') + brl(t.gainVsCurrent)],
]
const line = cells => cells.map((c, i) => (i === 0 ? String(c).padEnd(cols[i][1]) : String(c).padStart(cols[i][1]))).join('  ')
console.log(line(cols.map(c => c[0])))
console.log('-'.repeat(line(cols.map(c => c[0])).length))
for (const t of table) console.log(line(cols.map(c => c[2](t))))

// Why accuracy is the wrong metric here
const alwaysPays = accuracy(labels, labels.map(() => 0))
const mlpAt05 = accuracy(labels, p.mlp.map(v => (v >= 0.5 ? 1 : 0)))
const caughtAt05 = labels.filter((l, i) => l === 1 && p.mlp[i] >= 0.5).length
console.log(`\nAccuracy trap: "everyone pays" scores ${(alwaysPays * 100).toFixed(1)}% accuracy and catches 0 defaults.`)
console.log(`MLP at the default 0.5 threshold: ${(mlpAt05 * 100).toFixed(1)}% accuracy, catches ${caughtAt05} of ${labels.filter(Boolean).length} defaults.`)

// The pilot: the only place where we see how clients the current rule denies actually pay
const denied = test.map((r, i) => [r, i]).filter(([r]) => !r.atual_aprova)
const deniedBad = denied.filter(([r]) => r.outcome === 'bad').length
const mlpTakes = denied.filter(([r, i]) => known(r) && p.mlp[i] < cutoffs.mlp.cutoff)
const mlpTakesBad = mlpTakes.filter(([r]) => r.outcome === 'bad').length
const approvedByRule = test.map((r, i) => [r, i]).filter(([r]) => r.atual_aprova)
const mlpDrops = approvedByRule.filter(([r, i]) => !(known(r) && p.mlp[i] < cutoffs.mlp.cutoff))
const mlpDropsBad = mlpDrops.filter(([r]) => r.outcome === 'bad').length
const pilot = {
    deniedByCurrentRule: denied.length,
    deniedDefaultRate: deniedBad / denied.length,
    mlpApprovesOfThose: mlpTakes.length,
    mlpApprovedDefaultRate: mlpTakes.length ? mlpTakesBad / mlpTakes.length : 0,
    approvedByCurrentRule: approvedByRule.length,
    mlpDeniesOfThose: mlpDrops.length,
    mlpDeniedDefaults: mlpDropsBad,
}
console.log(`\nPilot contracts in the test set that the current rule would deny: ${pilot.deniedByCurrentRule} (default rate ${(pilot.deniedDefaultRate * 100).toFixed(1)}%).`)
console.log(`  The MLP approves ${pilot.mlpApprovesOfThose} of them; default rate among those: ${(pilot.mlpApprovedDefaultRate * 100).toFixed(1)}%.`)
console.log(`Contracts the current rule approves: ${pilot.approvedByCurrentRule}. The MLP denies ${pilot.mlpDeniesOfThose}, ${pilot.mlpDeniedDefaults} of which defaulted.`)

writeFileSync(new URL('metrics.json', CONFIG.resultsDir), JSON.stringify({
    testContracts: test.length,
    testDefaults: labels.filter(Boolean).length,
    policies: table,
    accuracyTrap: { alwaysPays, mlpAt05, caughtAt05 },
    pilot,
}, null, 2) + '\n')
console.log('\nSaved results/metrics.json')
