import pg from 'pg'
import { CONFIG } from './config.js'

// pg returns NUMERIC and BIGINT as strings to avoid precision loss. Money with 2 decimals and counts
// fit in a JS number, and the model needs numbers anyway.
pg.types.setTypeParser(pg.types.builtins.NUMERIC, Number)
pg.types.setTypeParser(pg.types.builtins.INT8, Number)

export const pool = new pg.Pool({ connectionString: CONFIG.databaseUrl })

export async function query(sql, params) {
    const { rows } = await pool.query(sql, params)
    return rows
}

// Historical contracts that have a label (approved and old enough to show a default)
export const loadLabeled = () =>
    query(`SELECT * FROM ml.v_orders WHERE eligible ORDER BY id_pedido`)

export const loadNewOrders = () =>
    query(`SELECT * FROM ml.v_orders WHERE tipo_base = 'novo' ORDER BY id_pedido`)
