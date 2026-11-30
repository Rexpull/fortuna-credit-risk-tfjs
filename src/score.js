import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { CONFIG } from './config.js'
import { loadNewOrders, neighborDefaultRate, pool } from './db.js'
import { encodeRow, inKnownRegion } from './features.js'
import { loadModel, predict } from './model.js'

// Applies the MLP policy to the 2,000 new orders (October 2026). There is no outcome for them here,
// so this is a decision file for the risk analyst, not a measurement. The AI suggests, the analyst
// decides: orders close to the cutoff are flagged for review.

const readJson = name => JSON.parse(readFileSync(new URL(name, CONFIG.artifactsDir), 'utf8'))
const { stats } = readJson('preprocess.json')
const { cutoffs, lateShare, payoff } = readJson('policy.json')
const cutoff = cutoffs.mlp.cutoff

const orders = await loadNewOrders()
// For the analyst: how the 20 most similar labeled clients paid (pgvector, see src/embed.js)
const neighbors = await neighborDefaultRate('novo', ['train', 'validation', 'test'], 20)
await pool.end()
const p = predict(await loadModel(new URL('mlp/', CONFIG.artifactsDir)), orders.map(r => encodeRow(r, stats)))

// Expected profit per R$ approved, from the model's own probability (an estimate, not an outcome)
const expectedRate = pd => (1 - pd) * ((1 - lateShare) * payoff.on_time + lateShare * payoff.late) + pd * payoff.bad

const decisions = orders.map((r, i) => {
    const known = inKnownRegion(r, stats)
    const approve = known && p[i] < cutoff
    return {
        id_pedido: r.id_pedido,
        id_cliente: r.id_cliente,
        p_default: p[i],
        decision: approve ? 'approve' : 'deny',
        approved_amount: approve ? r.valor_regra_30 : 0,
        // Close calls, and approvals of clients the current rule denies: the history has only ~200
        // labeled contracts like those (all from the pilot), so a person looks before money goes out
        review: (known && Math.abs(p[i] - cutoff) < CONFIG.reviewBand) || (approve && !r.atual_aprova),
        reason: !known ? 'outside the profiles the history has outcomes for'
            : approve ? 'estimated default risk below the cutoff' : 'estimated default risk above the cutoff',
        current_decision: r.atual_aprova ? 'approve' : 'deny',
        current_amount: r.atual_aprova ? r.valor_regra_30 : 0,
        similar_clients_default_rate: neighbors.get(r.id_pedido),
    }
})

mkdirSync(CONFIG.outputDir, { recursive: true })
const header = Object.keys(decisions[0])
const csv = [header.join(','), ...decisions.map(d => header.map(h =>
    typeof d[h] === 'number' && h === 'p_default' ? d[h].toFixed(4) : d[h]).join(','))].join('\n')
writeFileSync(new URL('decisions_new.csv', CONFIG.outputDir), csv + '\n')

const sum = (list, f) => list.reduce((acc, d) => acc + f(d), 0)
const model = decisions.filter(d => d.decision === 'approve')
const current = decisions.filter(d => d.current_decision === 'approve')
// Both policies lend the 30%-rule amount, so the same amount column works for either list
const expected = list => sum(list, d => d.current_amount + d.approved_amount > 0
    ? Math.max(d.current_amount, d.approved_amount) * expectedRate(d.p_default) : 0)
const brl = v => Math.round(v).toLocaleString('en-US')

console.log(`New orders: ${decisions.length}. MLP cutoff: p(default) < ${cutoff}`)
console.table({
    'current rule': { approved: current.length, 'amount R$': brl(sum(current, d => d.current_amount)), 'expected profit R$ (model estimate)': brl(expected(current)) },
    'MLP policy': { approved: model.length, 'amount R$': brl(sum(model, d => d.approved_amount)), 'expected profit R$ (model estimate)': brl(expected(model)) },
})
const both = decisions.filter(d => d.decision === 'approve' && d.current_decision === 'approve').length
console.log(`Same decision as the current rule: ${decisions.filter(d => d.decision === d.current_decision).length}; approved by both: ${both}`)
console.log(`Approved by the MLP but denied by the rule: ${model.length - both}; denied by the MLP but approved by the rule: ${current.length - both}`)
console.log(`Outside the known profiles (denied): ${decisions.filter(d => d.reason.startsWith('outside')).length}`)
console.log(`Flagged for analyst review (within ${CONFIG.reviewBand} of the cutoff, or approved against the rule): ${decisions.filter(d => d.review).length}`)
console.log('Saved output/decisions_new.csv')
