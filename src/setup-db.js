import { readFileSync } from 'node:fs'
import { pool, query } from './db.js'

const [hasData] = await query(`SELECT to_regclass('hackathon.pedidos') IS NOT NULL AS ok`)
if (!hasData.ok) {
    console.error(`Schema "hackathon" not found. Restore the dump first:
  docker compose up -d            (restores data/fortuna_hackathon.dump on first boot, port 55432)
  or: pg_restore --no-owner --no-privileges -d <db> data/fortuna_hackathon.dump`)
    process.exit(1)
}

await pool.query(readFileSync(new URL('../sql/ml_schema.sql', import.meta.url), 'utf8'))

// Bureau of the new orders: plain numeric CSV, no quoting
const [header, ...lines] = readFileSync(new URL('../data/bureau_novos.csv', import.meta.url), 'utf8')
    .trim().split(/\r?\n/)
const columns = header.split(',')
const rows = lines.map(line => line.split(','))
const placeholders = rows.map((_, i) =>
    `(${columns.map((_, j) => `$${i * columns.length + j + 1}`).join(',')})`).join(',')

const client = await pool.connect()
try {
    await client.query('BEGIN')
    await client.query('TRUNCATE ml.bureau_novos')
    await client.query(`INSERT INTO ml.bureau_novos (${columns.join(',')}) VALUES ${placeholders}`, rows.flat())
    await client.query('COMMIT')
} catch (err) {
    await client.query('ROLLBACK')
    throw err
} finally {
    client.release()
}

console.log('Orders by base (expected: historico 10000, novo 2000, all with bureau):')
console.table(await query(`
    SELECT tipo_base, count(*) AS orders, count(*) FILTER (WHERE tem_bureau) AS with_bureau
    FROM ml.v_orders GROUP BY 1 ORDER BY 1`))

console.log('Labeled contracts (approved, 6 installments + 90 days before the 2026-09-30 cutoff):')
console.table(await query(`
    SELECT count(*) AS contracts,
           count(*) FILTER (WHERE outcome = 'bad') AS bad,
           round(avg((outcome = 'bad')::int), 4) AS bad_rate,
           count(*) FILTER (WHERE outcome = 'late') AS late,
           count(*) FILTER (WHERE politica_aplicada = 'piloto') AS pilot,
           min(data_pedido) AS first_order, max(data_pedido) AS last_order
    FROM ml.v_orders WHERE eligible`))

console.log('Current policy on the new orders (reference from the hackathon: 1145 approved, 8856449.87):')
console.table(await query(`
    SELECT count(*) FILTER (WHERE atual_aprova) AS approved,
           sum(valor_regra_30) FILTER (WHERE atual_aprova) AS approved_amount
    FROM ml.v_orders WHERE tipo_base = 'novo'`))

await pool.end()
