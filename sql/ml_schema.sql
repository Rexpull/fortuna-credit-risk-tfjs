-- Everything this project adds lives in the "ml" schema. The hackathon tables (schema "hackathon")
-- are read only.
SET client_min_messages = warning;

CREATE SCHEMA IF NOT EXISTS ml;
CREATE EXTENSION IF NOT EXISTS vector;

-- Client embeddings: the 16 values of the MLP's second hidden layer, written by src/embed.js.
-- split = train | validation | test (labeled loans) or novo (new orders).
CREATE TABLE IF NOT EXISTS ml.client_vectors (
    id_pedido varchar(10) PRIMARY KEY,
    split text NOT NULL,
    outcome text,
    embedding vector(16) NOT NULL
);

-- Bureau data for the 2,000 new orders. In the hackathon it came from a flaky API; here it is loaded
-- from data/bureau_novos.csv. Same columns as hackathon.bureau, but keyed by client.
CREATE TABLE IF NOT EXISTS ml.bureau_novos (
    id_cliente varchar(10) PRIMARY KEY,
    score smallint NOT NULL,
    restricoes_ativas smallint NOT NULL,
    parcelas_outras_instituicoes numeric(12,2) NOT NULL,
    consultas_90_dias smallint NOT NULL,
    meses_historico_bureau smallint NOT NULL
);

-- One row per order (historical and new) with the raw features, the current policy and the label.
DROP VIEW IF EXISTS ml.v_orders;
CREATE VIEW ml.v_orders AS
WITH mov AS (
    -- 12 months of account activity before the order month (fewer for young accounts)
    SELECT m.id_cliente,
           count(*) AS meses_mov,
           avg(m.total_entradas) AS entradas_media,
           avg(m.entradas_salario) AS salario_medio,
           sum(m.total_saidas) / nullif(sum(m.total_entradas), 0) AS saidas_sobre_entradas,
           avg(m.saldo_medio) AS saldo_medio,
           min(m.saldo_minimo) AS pior_saldo,
           count(*) FILTER (WHERE m.saldo_minimo < 0) AS meses_saldo_negativo,
           count(*) FILTER (WHERE m.dias_cheque_especial > 0) AS meses_cheque_especial,
           coalesce(sum(m.dias_cheque_especial) FILTER (
               WHERE m.mes_referencia >= date_trunc('month', p.data_pedido) - interval '3 months'), 0) AS dias_cheque_especial_3m,
           -- Added after the organizers revealed the names of the hidden rules (see README)
           avg(m.total_saidas) AS saidas_media,
           coalesce(stddev_pop(m.total_entradas) / nullif(avg(m.total_entradas), 0), 0) AS instabilidade_entradas,
           avg(m.saldo_medio) FILTER (
               WHERE m.mes_referencia >= date_trunc('month', p.data_pedido) - interval '3 months') AS saldo_medio_3m,
           avg(m.saldo_medio) FILTER (
               WHERE m.mes_referencia < date_trunc('month', p.data_pedido) - interval '3 months') AS saldo_medio_antes,
           avg(m.total_entradas) FILTER (
               WHERE m.mes_referencia >= date_trunc('month', p.data_pedido) - interval '3 months') AS entradas_media_3m
    FROM hackathon.movimentacao_mensal m
    JOIN hackathon.pedidos p USING (id_cliente)
    GROUP BY m.id_cliente
),
inst AS (
    -- Fixed performance window: the first 6 installments
    SELECT id_pedido,
           bool_or(numero_parcela <= 6 AND dias_atraso >= 90) AS bad_6,
           bool_or(numero_parcela <= 6 AND dias_atraso > 0) AS late_6
    FROM hackathon.parcelas
    GROUP BY id_pedido
),
base AS (
    SELECT p.id_pedido, p.id_cliente, p.tipo_base, p.data_pedido::text AS data_pedido,
           p.valor_solicitado, p.prazo_meses, p.decisao, p.valor_aprovado, p.politica_aplicada,
           c.renda_declarada, c.tipo_vinculo,
           ((p.data_pedido - c.data_abertura_conta) / 30) AS meses_conta,
           coalesce(b.score, bn.score) AS score,
           coalesce(b.restricoes_ativas, bn.restricoes_ativas) AS restricoes_ativas,
           coalesce(b.parcelas_outras_instituicoes, bn.parcelas_outras_instituicoes) AS parcelas_outras_instituicoes,
           coalesce(b.consultas_90_dias, bn.consultas_90_dias) AS consultas_90_dias,
           coalesce(b.meses_historico_bureau, bn.meses_historico_bureau) AS meses_historico_bureau,
           0.03 / (1 - power(1.03, -p.prazo_meses)) AS fator_price,
           mov.meses_mov, mov.entradas_media, mov.salario_medio, mov.saidas_sobre_entradas,
           mov.saldo_medio, mov.pior_saldo, mov.meses_saldo_negativo, mov.meses_cheque_especial,
           mov.dias_cheque_especial_3m,
           mov.saidas_media, mov.instabilidade_entradas,
           mov.saldo_medio_3m, mov.saldo_medio_antes, mov.entradas_media_3m,
           inst.bad_6, inst.late_6,
           -- the contract had time to show 90+ days late on installment 6 before the data cutoff
           (p.decisao = 'aprovado'
               AND p.data_pedido + interval '6 months' + interval '90 days' <= date '2026-09-30') AS eligible
    FROM hackathon.pedidos p
    JOIN hackathon.clientes c USING (id_cliente)
    LEFT JOIN hackathon.bureau b ON b.id_pedido = p.id_pedido
    LEFT JOIN ml.bureau_novos bn ON bn.id_cliente = p.id_cliente AND p.tipo_base = 'novo'
    LEFT JOIN mov ON mov.id_cliente = p.id_cliente
    LEFT JOIN inst ON inst.id_pedido = p.id_pedido
),
amounts AS (
    SELECT base.*,
           -- current policy: rules 1-3 approve or deny; rule 4 caps the amount at 30% of income
           (score > 600 AND renda_declarada > 2000 AND restricoes_ativas = 0) AS atual_aprova,
           least(valor_solicitado,
                 floor((0.30 * renda_declarada + 0.005) / fator_price * 100) / 100) AS valor_regra_30
    FROM base
),
credit AS (
    -- the amount the client gets: the real one in history, the 30% rule for new orders
    SELECT amounts.*, coalesce(valor_aprovado, valor_regra_30) AS valor_credito
    FROM amounts
)
SELECT credit.*,
       score IS NOT NULL AS tem_bureau,
       round(valor_credito * fator_price / renda_declarada, 4) AS comprometimento,
       round((valor_credito * fator_price + parcelas_outras_instituicoes) / renda_declarada, 4) AS comprometimento_total,
       round(salario_medio / renda_declarada, 4) AS salario_sobre_renda,
       -- Hidden-rule features (names revealed after the hackathon; the definitions are my guess)
       round(valor_solicitado / renda_declarada, 4) AS valor_sobre_renda,             -- disproportionate request
       round(entradas_media / renda_declarada, 4) AS entradas_sobre_renda,            -- shell account / inflated income
       round((entradas_media - saidas_media) / (valor_credito * fator_price), 4) AS sobra_sobre_parcela, -- payment capacity
       round(coalesce(saldo_medio_3m - saldo_medio_antes, 0) / renda_declarada, 4) AS tendencia_saldo_3m, -- recent squeeze
       round(coalesce(entradas_media_3m / nullif(entradas_media, 0), 1), 4) AS tendencia_entradas_3m,
       CASE WHEN NOT eligible THEN NULL
            WHEN bad_6 THEN 'bad'
            WHEN late_6 THEN 'late'
            ELSE 'on_time'
       END AS outcome
FROM credit;
