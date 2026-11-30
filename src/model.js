import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import * as tf from '@tensorflow/tfjs'

// A single neuron with sigmoid IS a logistic regression: weighted sum of the features, squashed into
// a probability. It is the honest baseline for the network.
export function buildLogistic(inputDim, { learningRate }, seed) {
    const model = tf.sequential()
    model.add(tf.layers.dense({
        inputShape: [inputDim], units: 1, activation: 'sigmoid',
        kernelInitializer: tf.initializers.glorotUniform({ seed }),
    }))
    model.compile({ optimizer: tf.train.adam(learningRate), loss: 'binaryCrossentropy' })
    return model
}

// Small network: ~3.8k rows do not support a big one. L2 instead of dropout keeps runs reproducible
// (seeded dropout in tfjs repeats the same mask every batch).
export function buildMlp(inputDim, { learningRate, l2 }, seed) {
    const model = tf.sequential()
    const regularizer = tf.regularizers.l2({ l2 })
    model.add(tf.layers.dense({
        inputShape: [inputDim], units: 32, activation: 'relu', kernelRegularizer: regularizer,
        kernelInitializer: tf.initializers.glorotUniform({ seed }),
    }))
    model.add(tf.layers.dense({
        units: 16, activation: 'relu', kernelRegularizer: regularizer,
        kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 1 }),
    }))
    model.add(tf.layers.dense({
        units: 1, activation: 'sigmoid',
        kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 2 }),
    }))
    model.compile({ optimizer: tf.train.adam(learningRate), loss: 'binaryCrossentropy' })
    return model
}

// Seeded PRNG (mulberry32): same split and same batch order on every run.
export function seededRandom(seed) {
    let a = seed
    return () => {
        a |= 0; a = (a + 0x6D2B79F5) | 0
        let t = Math.imul(a ^ (a >>> 15), 1 | a)
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    }
}

export function shuffled(array, random) {
    const copy = [...array]
    for (let i = copy.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1))
        ;[copy[i], copy[j]] = [copy[j], copy[i]]
    }
    return copy
}

const lossOf = (model, xs, ys) => tf.tidy(() => {
    const out = model.evaluate(xs, ys)
    return (Array.isArray(out) ? out[0] : out).dataSync()[0]
})

// One epoch at a time so we control the shuffle (seeded) and keep the weights of the best epoch:
// tfjs earlyStopping does not support restoreBestWeights yet.
export async function fitWithEarlyStopping(model, train, validation, { batchSize, maxEpochs, patience }, seed) {
    const random = seededRandom(seed)
    const xVal = tf.tensor2d(validation.x)
    const yVal = tf.tensor2d(validation.y, [validation.y.length, 1])
    const history = []
    let best = { loss: Infinity, epoch: -1, weights: null }

    for (let epoch = 0; epoch < maxEpochs && epoch - best.epoch <= patience; epoch++) {
        const order = shuffled(train.x.map((_, i) => i), random)
        const xs = tf.tensor2d(order.map(i => train.x[i]))
        const ys = tf.tensor2d(order.map(i => train.y[i]), [order.length, 1])
        const { history: h } = await model.fit(xs, ys, { epochs: 1, batchSize, shuffle: false, verbose: 0 })
        tf.dispose([xs, ys])

        const valLoss = lossOf(model, xVal, yVal)
        history.push({ epoch: epoch + 1, loss: h.loss[0], valLoss })
        if (valLoss < best.loss) {
            best.weights?.forEach(w => w.dispose())
            best = { loss: valLoss, epoch, weights: model.getWeights().map(w => w.clone()) }
        }
    }

    model.setWeights(best.weights)
    best.weights.forEach(w => w.dispose())
    tf.dispose([xVal, yVal])
    return { history, bestEpoch: best.epoch + 1, bestValLoss: best.loss }
}

export function predict(model, x) {
    return tf.tidy(() => Array.from(model.predict(tf.tensor2d(x)).dataSync()))
}

// Without tfjs-node (it fails to install on Windows) model.save('file://') does not exist,
// so topology and weights are written by hand.
export async function saveModel(model, dir) {
    mkdirSync(dir, { recursive: true })
    await model.save(tf.io.withSaveHandler(async artifacts => {
        const weights = Array.isArray(artifacts.weightData)
            ? tf.io.concatenateArrayBuffers(artifacts.weightData)
            : artifacts.weightData
        writeFileSync(new URL('model.json', dir), JSON.stringify({
            modelTopology: artifacts.modelTopology,
            weightSpecs: artifacts.weightSpecs,
        }))
        writeFileSync(new URL('weights.bin', dir), Buffer.from(weights))
        return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } }
    }))
}

export async function loadModel(dir) {
    const { modelTopology, weightSpecs } = JSON.parse(readFileSync(new URL('model.json', dir), 'utf8'))
    const buf = readFileSync(new URL('weights.bin', dir))
    const weightData = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
    return tf.loadLayersModel(tf.io.fromMemory({ modelTopology, weightSpecs, weightData }))
}
