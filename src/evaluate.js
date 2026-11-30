import { readFileSync, writeFileSync } from 'node:fs'
import { CONFIG } from './config.js'
import { loadLabeled, pool } from './db.js'
import { encodeRow, inKnownRegion } from './features.js'
import { accuracy, auc, ks, policyResult } from './metrics.js'
import { loadModel, predict } from './model.js'

const readJson = name => JSON.parse(readFileSync(new URL(name, CONFIG.artifactsDir), 'utf8'))
const { stats } = readJson('preprocess.json')
const split = readJson('split.json')
const { cutoffs } = readJson('policy.json')

const rows = await loadLabeled()
await pool.end()
const byId = new Map(rows.map(r => [r.id_pedido, r]))
const test = split.test.map(id => byId.get(id))
const labels = test.map(r => (r.outcome === 'bad' ? 1 : 0))
const x = test.map(r => encodeRow(r, stats))

const p = {
    logistic: predict(await loadModel(new URL('logistic/', CONFIG.artifactsDir)), x),
    mlp: predict(await loadModel(new URL('mlp/', CONFIG.artifactsDir)), x),
}
const known = r => inKnownRegion(r, stats)

const policies = {
    'Current rule (score > 600, income > 2000, no restrictions)': { approve: r => r.atual_aprova },
    'Approve everyone (what history approved)': { approve: () => true },
    [`Dumb baseline: bureau score > ${cutoffs.score.minScoreExclusive}`]: {
        approve: r => r.score > cutoffs.score.minScoreExclusive, risk: test.map(r => -r.score),
    },
    [`Logistic regression (1 neuron), p < ${cutoffs.logistic.cutoff}`]: {
        approve: (r, i) => known(r) && p.logistic[i] < cutoffs.logistic.cutoff, risk: p.logistic,
    },
    [`MLP 32-16-1, p < ${cutoffs.mlp.cutoff}`]: {
        approve: (r, i) => known(r) && p.mlp[i] < cutoffs.mlp.cutoff, risk: p.mlp,
    },
}

const current = policyResult(test, policies[Object.keys(policies)[0]].approve, CONFIG.payoff)
const brl = v => Math.round(v).toLocaleString('en-US')
const table = Object.entries(policies).map(([name, { approve, risk }]) => {
    const r = policyResult(test, approve, CONFIG.payoff)
    return {
        policy: name,
        auc: risk ? auc(labels, risk) : null,
        ks: risk ? ks(labels, risk) : null,
        approved: r.approved,
        approvedAmount: r.approvedAmount,
        defaults: r.bads,
        defaultRate: r.badRate,
        profit: r.profit,
        gainVsCurrent: r.profit - current.profit,
    }
})

console.log(`Test set: ${test.length} contracts never seen in training, ${labels.filter(Boolean).length} defaults (90+ days late within the first 6 installments)\n`)
console.table(table.map(t => ({
    policy: t.policy,
    AUC: t.auc?.toFixed(3) ?? '-',
    KS: t.ks?.toFixed(3) ?? '-',
    approved: t.approved,
    'defaults (rate)': `${t.defaults} (${(t.defaultRate * 100).toFixed(1)}%)`,
    'profit R$': brl(t.profit),
    'gain vs current R$': brl(t.gainVsCurrent),
})))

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
