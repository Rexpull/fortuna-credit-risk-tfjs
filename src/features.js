// Turns an order (a DB row) into the numeric vector the network reads.
// Left out on purpose: genero, estado_civil, idade, cep (sensitive or a proxy for them) and profissao
// (free text).

export const NUMERIC = [
    'renda_declarada', 'meses_conta',
    'score', 'restricoes_ativas', 'parcelas_outras_instituicoes', 'consultas_90_dias', 'meses_historico_bureau',
    'valor_credito', 'comprometimento', 'comprometimento_total', 'salario_sobre_renda',
    'meses_mov', 'entradas_media', 'saidas_sobre_entradas', 'saldo_medio', 'pior_saldo',
    'meses_saldo_negativo', 'meses_cheque_especial', 'dias_cheque_especial_3m',
    // Hidden-rule features (see README): disproportionate request, shell account, payment capacity,
    // unstable income, recent squeeze
    'valor_sobre_renda', 'entradas_sobre_renda', 'sobra_sobre_parcela', 'instabilidade_entradas',
    'tendencia_saldo_3m', 'tendencia_entradas_3m',
]

// Money is skewed (a few large balances): log first, so one rich client does not squash everyone
// else into 0.0x after the min-max.
const LOG = new Set(['renda_declarada', 'parcelas_outras_instituicoes', 'valor_credito', 'entradas_media', 'saldo_medio', 'pior_saldo',
    'valor_sobre_renda', 'sobra_sobre_parcela'])

export const CATEGORICAL = {
    tipo_vinculo: ['assalariado', 'autonomo', 'empresario', 'aposentado'],
    prazo_meses: [6, 12, 18, 24, 36],
}

export const signedLog = x => Math.sign(x) * Math.log1p(Math.abs(x))

function rawValue(row, column) {
    const v = Number(row[column])
    if (!Number.isFinite(v)) return 0 // e.g. saidas_sobre_entradas with zero inflow
    return LOG.has(column) ? signedLog(v) : v
}

function quantile(sorted, q) {
    const pos = (sorted.length - 1) * q
    const lo = Math.floor(pos)
    const hi = Math.ceil(pos)
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
}

// Min-max with the 1st and 99th percentiles of the TRAINING rows. The same numbers are reused for
// validation, test and new orders; anything outside is clipped to [0, 1].
export function fitStats(trainRows) {
    const ranges = {}
    for (const column of NUMERIC) {
        const values = trainRows.map(r => rawValue(r, column)).sort((a, b) => a - b)
        ranges[column] = { min: quantile(values, 0.01), max: quantile(values, 0.99) }
    }
    return {
        ranges,
        // Profiles the history has outcomes for. Outside this box the model would be guessing.
        knownRegion: {
            minScore: Math.min(...trainRows.map(r => r.score)),
            maxRestricoes: Math.max(...trainRows.map(r => r.restricoes_ativas)),
            minRenda: Math.min(...trainRows.map(r => r.renda_declarada)),
        },
    }
}

export const featureNames = () => [
    ...NUMERIC,
    ...Object.entries(CATEGORICAL).flatMap(([column, values]) => values.map(v => `${column}=${v}`)),
]

const clip01 = x => Math.min(1, Math.max(0, x))

export function encodeRow(row, stats) {
    const numeric = NUMERIC.map(column => {
        const { min, max } = stats.ranges[column]
        return max === min ? 0 : clip01((rawValue(row, column) - min) / (max - min))
    })
    const oneHot = Object.entries(CATEGORICAL).flatMap(([column, values]) =>
        values.map(v => (String(row[column]) === String(v) ? 1 : 0)))
    return [...numeric, ...oneHot]
}

// The same order with a different loan amount: the amount and the two installment-to-income ratios
// change, everything else stays. Used to ask the model "and if we lent less?".
export function withAmount(row, amount) {
    const installment = amount * row.fator_price
    return {
        ...row,
        valor_credito: amount,
        comprometimento: installment / row.renda_declarada,
        comprometimento_total: (installment + row.parcelas_outras_instituicoes) / row.renda_declarada,
        sobra_sobre_parcela: (row.entradas_media - row.saidas_media) / installment,
    }
}

export const inKnownRegion =(row, { knownRegion: k }) =>
    row.score >= k.minScore && row.restricoes_ativas <= k.maxRestricoes && row.renda_declarada >= k.minRenda
