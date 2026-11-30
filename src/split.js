import { seededRandom, shuffled } from './model.js'

// Stratified random split: each (bad?, policy) group is shuffled and cut with the same proportions,
// so train, validation and test keep the same bad rate and the same share of pilot contracts.
export function stratifiedSplit(rows, { train, validation }, seed) {
    const random = seededRandom(seed)
    const groups = new Map()
    for (const row of rows) {
        const key = `${row.outcome === 'bad'}|${row.politica_aplicada}`
        if (!groups.has(key)) groups.set(key, [])
        groups.get(key).push(row)
    }
    const result = { train: [], validation: [], test: [] }
    for (const key of [...groups.keys()].sort()) {
        const group = shuffled(groups.get(key), random)
        const nTrain = Math.round(group.length * train)
        const nValidation = Math.round(group.length * validation)
        result.train.push(...group.slice(0, nTrain))
        result.validation.push(...group.slice(nTrain, nTrain + nValidation))
        result.test.push(...group.slice(nTrain + nValidation))
    }
    return result
}
