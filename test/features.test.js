import { test } from 'node:test'
import assert from 'node:assert/strict'
import { CATEGORICAL, NUMERIC, encodeRow, featureNames, fitStats, inKnownRegion, signedLog } from '../src/features.js'
import { stratifiedSplit } from '../src/split.js'

const row = (overrides = {}) => ({
    ...Object.fromEntries(NUMERIC.map(c => [c, 100])),
    score: 650, restricoes_ativas: 0, renda_declarada: 3000,
    tipo_vinculo: 'autonomo', prazo_meses: 12,
    ...overrides,
})

test('signed log keeps the sign of negative balances', () => {
    assert.equal(signedLog(0), 0)
    assert.ok(signedLog(-1000) < 0)
    assert.equal(signedLog(-1000), -signedLog(1000))
})

test('vector length matches the feature names and values stay in [0, 1]', () => {
    const train = [row({ score: 500 }), row({ score: 700 }), row({ score: 900 })]
    const stats = fitStats(train)
    const v = encodeRow(row({ score: 2000, comprometimento: -5 }), stats) // outside the training range
    assert.equal(v.length, featureNames().length)
    assert.ok(v.every(x => x >= 0 && x <= 1))
})

test('one-hot: exactly one 1 per categorical column', () => {
    const stats = fitStats([row(), row({ score: 700 })])
    const v = encodeRow(row({ tipo_vinculo: 'aposentado', prazo_meses: 36 }), stats)
    let offset = NUMERIC.length
    for (const values of Object.values(CATEGORICAL)) {
        const block = v.slice(offset, offset + values.length)
        assert.equal(block.reduce((a, b) => a + b, 0), 1)
        offset += values.length
    }
})

test('known region comes from the training rows', () => {
    const stats = fitStats([row({ score: 452, restricoes_ativas: 1, renda_declarada: 1550 }), row()])
    assert.equal(inKnownRegion(row({ score: 452 }), stats), true)
    assert.equal(inKnownRegion(row({ score: 451 }), stats), false)
    assert.equal(inKnownRegion(row({ restricoes_ativas: 2 }), stats), false)
})

test('stratified split is reproducible and keeps every row once', () => {
    const rows = Array.from({ length: 200 }, (_, i) => ({
        id_pedido: `P-${i}`, outcome: i % 10 === 0 ? 'bad' : 'on_time', politica_aplicada: i % 4 ? 'atual' : 'piloto',
    }))
    const a = stratifiedSplit(rows, { train: 0.6, validation: 0.2 }, 42)
    const b = stratifiedSplit(rows, { train: 0.6, validation: 0.2 }, 42)
    assert.deepEqual(a.test.map(r => r.id_pedido), b.test.map(r => r.id_pedido))
    const ids = [...a.train, ...a.validation, ...a.test].map(r => r.id_pedido)
    assert.equal(new Set(ids).size, rows.length)
    assert.equal(a.test.filter(r => r.outcome === 'bad').length, 4) // 20% of the 20 bads
})
