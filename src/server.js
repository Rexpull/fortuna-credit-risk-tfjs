import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { extname } from 'node:path'

// Tiny dashboard: replays the saved training history and shows the test-set results.
// No database or model needed, it only reads results/*.json written by train and evaluate.
const PORT = Number(process.env.PORT ?? 3000)
const routes = {
    '/': ['../web/index.html', 'text/html; charset=utf-8'],
    '/api/history': ['../results/history.json', 'application/json'],
    '/api/metrics': ['../results/metrics.json', 'application/json'],
}

createServer(async (req, res) => {
    const route = routes[new URL(req.url, 'http://localhost').pathname]
    if (!route) return res.writeHead(404).end('Not found')
    try {
        const body = await readFile(new URL(route[0], import.meta.url))
        res.writeHead(200, { 'Content-Type': route[1] }).end(body)
    } catch {
        res.writeHead(500).end(`Missing ${route[0].slice(3)}: run npm run train and npm run evaluate first`)
    }
}).listen(PORT, () => console.log(`Dashboard on http://localhost:${PORT}`))
