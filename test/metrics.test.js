import { test } from 'node:test'
import assert from 'node:assert/strict'
import { accuracy, auc, bestCutoff, ks, policyResult } from '../src/metrics.js'

test('AUC: perfect ranking is 1, inverted is 0, all ties is 0.5', () => {
    const labels = [0, 0, 1, 1]
    assert.equal(auc(labels, [0.1, 0.2, 0.8, 0.9]), 1)
    assert.equal(auc(labels, [0.9, 0.8, 0.2, 0.1]), 0)
    assert.equal(auc(labels, [0.5, 0.5, 0.5, 0.5]), 0.5)
})

test('AUC: one bad ranked below one good', () => {
    // pairs (bad, good): (0.7 > 0.1) (0.7 > 0.4) (0.3 > 0.1) (0.3 < 0.4) -> 3 of 4
    assert.equal(auc([0, 0, 1, 1], [0.1, 0.4, 0.3, 0.7]), 0.75)
})

test('KS: perfect separation is 1', () => {
    assert.equal(ks([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1)
})

test('accuracy of "everyone pays" equals the share of good contracts', () => {
    assert.equal(accuracy([0, 0, 0, 1], [0, 0, 0, 0]), 0.75)
})

test('policy result matches the example in the hackathon manual (-1,200)', () => {
    const payoff = { on_time: 0.15, late: 0.05, bad: -0.60 }
    const rows = [
        { valor_credito: 10000, outcome: 'on_time', approve: true },
        { valor_credito: 6000, outcome: 'late', approve: true },
        { valor_credito: 5000, outcome: 'bad', approve: true },
        { valor_credito: 8000, outcome: 'on_time', approve: false },
    ]
    const result = policyResult(rows, r => r.approve, payoff)
    assert.equal(Math.round(result.profit), -1200)
    assert.equal(result.approved, 3)
    assert.equal(result.bads, 1)
})

test('best cutoff stops before the risky contract', () => {
    const payoff = { on_time: 0.15, late: 0.05, bad: -0.60 }
    const rows = [
        { valor_credito: 1000, outcome: 'on_time' },
        { valor_credito: 1000, outcome: 'on_time' },
        { valor_credito: 1000, outcome: 'bad' },
    ]
    const best = bestCutoff(rows, [0.05, 0.10, 0.40], [0.08, 0.2, 0.5], payoff)
    assert.equal(best.cutoff, 0.2)
    assert.equal(Math.round(best.profit), 300)
})
