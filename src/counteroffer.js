import { encodeRow, withAmount } from './features.js'
import { predict } from './model.js'

// Counteroffer: instead of only approve or deny, lend the largest share of the amount whose
// predicted default risk is below the cutoff. The model sees amount and installment-to-income, so
// a smaller loan can move a client below the cutoff.
export const FRACTIONS = [1, 0.75, 0.5, 0.25]

// risks[i][k] = predicted p(default) for row i at FRACTIONS[k] of its base amount
export function riskByAmount(model, rows, stats, baseAmount = r => r.valor_credito) {
    const x = rows.flatMap(r => FRACTIONS.map(f => encodeRow(withAmount(r, baseAmount(r) * f), stats)))
    const p = predict(model, x)
    return rows.map((_, i) => FRACTIONS.map((_, k) => p[i * FRACTIONS.length + k]))
}

// Share of the base amount to lend (0 = deny)
export function offerFraction(risks, cutoff) {
    const k = risks.findIndex(p => p < cutoff)
    return k === -1 ? 0 : FRACTIONS[k]
}
