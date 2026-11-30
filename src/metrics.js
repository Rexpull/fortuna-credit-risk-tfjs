// Written by hand on purpose: these are the numbers the whole project argues with, so they get tests.

// ROC AUC = chance that a random bad contract gets a higher risk score than a random good one.
// Rank-based (Mann-Whitney), ties count as half.
export function auc(labels, scores) {
    const order = scores.map((s, i) => [s, labels[i]]).sort((a, b) => a[0] - b[0])
    let rankSumPositives = 0
    let positives = 0
    for (let i = 0; i < order.length;) {
        let j = i
        while (j < order.length && order[j][0] === order[i][0]) j++
        const averageRank = (i + 1 + j) / 2
        for (let k = i; k < j; k++) {
            if (order[k][1] === 1) { rankSumPositives += averageRank; positives++ }
        }
        i = j
    }
    const negatives = order.length - positives
    if (positives === 0 || negatives === 0) return NaN
    return (rankSumPositives - positives * (positives + 1) / 2) / (positives * negatives)
}

// KS = largest gap between the cumulative share of bads and of goods when sorted by risk.
export function ks(labels, scores) {
    const order = scores.map((s, i) => [s, labels[i]]).sort((a, b) => b[0] - a[0])
    const positives = labels.filter(l => l === 1).length
    const negatives = labels.length - positives
    let tp = 0
    let fp = 0
    let best = 0
    for (let i = 0; i < order.length; i++) {
        order[i][1] === 1 ? tp++ : fp++
        if (i + 1 < order.length && order[i + 1][0] === order[i][0]) continue
        best = Math.max(best, Math.abs(tp / positives - fp / negatives))
    }
    return best
}

export function accuracy(labels, predicted) {
    return labels.filter((l, i) => l === predicted[i]).length / labels.length
}

// Result of a policy with the hackathon scoring: each approved contract earns or loses a share of
// the approved amount; a denied one is 0. `decide` returns true (lend the full amount), false/0
// (deny) or the amount to lend. A smaller amount keeps the observed outcome: we cannot see if the
// client would have paid a smaller loan, so the lever is measured on the conservative side.
export function policyResult(rows, decide, payoff) {
    let approved = 0
    let approvedAmount = 0
    let reduced = 0
    let bads = 0
    let badAmount = 0
    let profit = 0
    rows.forEach((row, i) => {
        const decision = decide(row, i)
        const amount = decision === true ? row.valor_credito : Number(decision) || 0
        if (amount <= 0) return
        approved++
        approvedAmount += amount
        if (amount < row.valor_credito) reduced++
        profit += payoff[row.outcome] * amount
        if (row.outcome === 'bad') { bads++; badAmount += amount }
    })
    return { approved, approvedAmount, reduced, bads, badAmount, badRate: approved ? bads / approved : 0, profit }
}

// Pick the cutoff that maximizes profit on the given rows (the validation set, never the test set).
// makeDecision(cutoff) returns the decide function for that cutoff.
export function tuneCutoff(rows, candidates, makeDecision, payoff) {
    let best = { cutoff: candidates[0], profit: -Infinity }
    for (const cutoff of candidates) {
        const { profit } = policyResult(rows, makeDecision(cutoff), payoff)
        if (profit > best.profit) best = { cutoff, profit }
    }
    return best
}

export const bestCutoff = (rows, scores, candidates, payoff, extraRule = () => true) =>
    tuneCutoff(rows, candidates, cutoff => (r, i) => extraRule(r) && scores[i] < cutoff, payoff)
