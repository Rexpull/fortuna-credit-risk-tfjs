import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { CONFIG } from './config.js'

// With 72 defaults in the test set, one split could be luck: rerun train + embed + evaluate with six split
// seeds and save each policy's gain over the current rule. Ends with the default seed again, so
// artifacts/, the vectors in pgvector and results/metrics.json match the README. Takes about 5 minutes.
const SEEDS = [42, 1, 2, 3, 4, 5]
const run = (script, seed) => execFileSync(process.execPath, [`src/${script}.js`], {
    cwd: new URL('..', import.meta.url), env: { ...process.env, SEED: String(seed) }, stdio: 'ignore',
})
const readMetrics = () => JSON.parse(readFileSync(new URL('metrics.json', CONFIG.resultsDir), 'utf8'))

const gains = {}
const aucs = {}
for (const seed of [...SEEDS.slice(1), SEEDS[0]]) {
    console.log(`seed ${seed}...`)
    run('train', seed)
    run('embed', seed)
    run('evaluate', seed)
    for (const p of readMetrics().policies) {
        if (p.short === 'Current rule' || p.short.startsWith('Approve all')) continue
        const key = p.short.startsWith('Score') ? 'Score > cutoff' : p.short.startsWith('Neighbors') ? 'Neighbors (pgvector)' : p.short
        ;(gains[key] ??= {})[seed] = Math.round(p.gainVsCurrent)
        ;(aucs[key] ??= {})[seed] = p.auc
    }
}

const ordered = obj => Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, SEEDS.map(s => v[s])]))
writeFileSync(new URL('seeds.json', CONFIG.resultsDir), JSON.stringify({
    _about: 'Test-set results for six split seeds (npm run seeds). Each value is a full SEED=<seed> train + embed + evaluate run.',
    seeds: SEEDS,
    gainVsCurrent: ordered(gains),
    auc: ordered(aucs),
}, null, 2) + '\n')

const fmt = v => `${v >= 0 ? '+' : '-'}${Math.round(Math.abs(v) / 1000)}k`
console.log('\nGain over the current rule, six splits (min / mean / max):')
for (const [k, v] of Object.entries(ordered(gains))) {
    const mean = v.reduce((a, b) => a + b, 0) / v.length
    console.log(`  ${k.padEnd(20)} ${fmt(Math.min(...v))} / ${fmt(mean)} / ${fmt(Math.max(...v))}`)
}
console.log('Saved results/seeds.json')
