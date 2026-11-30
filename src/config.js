import { existsSync } from 'node:fs'

const envFile = new URL('../.env', import.meta.url)
if (existsSync(envFile)) process.loadEnvFile(envFile)

export const CONFIG = {
    databaseUrl: process.env.DATABASE_URL ?? 'postgres://postgres@localhost:55432/fortuna', // docker compose up -d
    seed: Number(process.env.SEED ?? 42), // SEED=7 npm run train -- to check how much the split matters

    // Stratified random split (see README: why not a time split here)
    split: { train: 0.6, validation: 0.2 },

    logistic: { learningRate: 0.01, batchSize: 64, maxEpochs: 300, patience: 20 },
    mlp: { learningRate: 0.001, batchSize: 64, maxEpochs: 300, patience: 20, l2: 1e-3 },

    // Hackathon scoring, as a share of the approved amount (net of funding, operation and recovery)
    payoff: { on_time: 0.15, late: 0.05, bad: -0.60 },

    // New orders this close to the cutoff go to the risk analyst
    reviewBand: 0.02,

    artifactsDir: new URL('../artifacts/', import.meta.url),
    resultsDir: new URL('../results/', import.meta.url),
    outputDir: new URL('../output/', import.meta.url),
}
