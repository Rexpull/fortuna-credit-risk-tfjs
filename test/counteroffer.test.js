import { test } from 'node:test'
import assert from 'node:assert/strict'
import { offerFraction } from '../src/counteroffer.js'
import { withAmount } from '../src/features.js'
import { policyResult } from '../src/metrics.js'

test('counteroffer lends the largest share whose risk is below the cutoff', () => {
    assert.equal(offerFraction([0.08, 0.06, 0.05, 0.04], 0.10), 1)
    assert.equal(offerFraction([0.20, 0.15, 0.09, 0.07], 0.10), 0.5)
    assert.equal(offerFraction([0.30, 0.25, 0.20, 0.15], 0.10), 0)
})

test('a smaller amount recomputes the installment-to-income ratios', () => {
    const row = { valor_credito: 10000, fator_price: 0.1, renda_declarada: 5000, parcelas_outras_instituicoes: 500 }
    const half = withAmount(row, 5000)
    assert.equal(half.valor_credito, 5000)
    assert.equal(half.comprometimento, 0.1)          // 500 / 5000
    assert.equal(half.comprometimento_total, 0.2)    // (500 + 500) / 5000
})

test('a reduced loan keeps its outcome and scales profit with the amount', () => {
    const payoff = { on_time: 0.15, late: 0.05, bad: -0.60 }
    const rows = [{ valor_credito: 10000, outcome: 'bad' }, { valor_credito: 10000, outcome: 'on_time' }]
    const r = policyResult(rows, () => 5000, payoff)
    assert.equal(Math.round(r.profit), -3000 + 750)
    assert.equal(r.reduced, 2)
})
