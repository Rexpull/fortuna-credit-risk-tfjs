import pg from 'pg'
import { CONFIG } from './config.js'

// pg returns NUMERIC and BIGINT as strings to avoid precision loss. Money with 2 decimals and counts
// fit in a JS number, and the model needs numbers anyway.
pg.types.setTypeParser(pg.types.builtins.NUMERIC, Number)
pg.types.setTypeParser(pg.types.builtins.INT8, Number)

// pgvector: the HNSW index looks at only ef_search candidates (default 40), fewer than the k we ask
// for. iterative_scan keeps searching until the LIMIT is filled, also with the split filter.
export const pool = new pg.Pool({
    connectionString: CONFIG.databaseUrl,
    options: '-c hnsw.ef_search=200 -c hnsw.iterative_scan=relaxed_order',
})

export async function query(sql, params) {
    const { rows } = await pool.query(sql, params)
    return rows
}

// Historical contracts that have a label (approved and old enough to show a default)
export const loadLabeled = () =>
    query(`SELECT * FROM ml.v_orders WHERE eligible ORDER BY id_pedido`)

export const loadNewOrders = () =>
    query(`SELECT * FROM ml.v_orders WHERE tipo_base = 'novo' ORDER BY id_pedido`)

// Share of defaults among the k nearest labeled loans (L2 distance between embeddings), for every
// row of querySplit. The neighbors come only from baseSplits, so test loans never see each other.
export async function neighborDefaultRate(querySplit, baseSplits, k) {
    const rows = await query(`
        SELECT q.id_pedido, avg((n.outcome = 'bad')::int)::float AS rate
          FROM ml.client_vectors q
          CROSS JOIN LATERAL (
                SELECT b.outcome FROM ml.client_vectors b
                 WHERE b.split = ANY($2::text[])
                 ORDER BY b.embedding <-> q.embedding
                 LIMIT $3) n
         WHERE q.split = $1
         GROUP BY q.id_pedido`, [querySplit, baseSplits, k])
    return new Map(rows.map(r => [r.id_pedido, r.rate]))
}
