# Fortuna credit risk with TensorFlow.js

Can a small neural network beat a fixed credit policy on real-looking lending data? This repo takes
the dataset from an internal hackathon (GOW Hackathon 2026, "Fortuna Crédito" challenge), trains a
default model with **TensorFlow.js in Node.js**, and measures it the way a lender would: in money,
on contracts the model never saw, against the rule that is in production today.

![npm run train with the validation-loss curves, npm run embed into pgvector, then npm run evaluate with the gain of each policy over the current rule](docs/demo.gif)

The hackathon itself did not require machine learning. This is a follow-up study project for the
first course of my postgraduate program in AI Engineering ("AI and LLM Fundamentals for
Programmers").

## The problem

Fortuna Crédito (a fictional fintech) lends up to R$ 30k at 3% a month. Its approval rule has not
changed in over a year:

1. bureau score > 600
2. declared income > R$ 2,000
3. zero active restrictions in the bureau
4. installment ≤ 30% of income (in practice this rule caps the amount instead of denying)

The client suspects the rule **denies people who would pay** and **approves people who will not**.
The hackathon scored each approved loan as a share of the approved amount:

| Outcome | Result |
|---|---|
| Paid on time | +15% |
| Paid late | +5% |
| Defaulted | −60% |
| Denied | 0 |

One default wipes out the profit of four good loans. That asymmetry drives every decision below.

## Data

PostgreSQL dump in `data/` (schema `hackathon`): 12,000 clients, 12,000 orders (10,000 historical,
Oct 2024 to Sep 2026, plus 2,000 new ones from Oct 2026), 132k months of account activity, the
bureau check of each order and 136k installments. All people are synthetic.

- `clientes`: income, employment type, account opening date (plus gender, marital status, birth date
  and ZIP code, **which the model does not use**)
- `pedidos`: amount, term (6 to 36 months), decision, approved amount, which policy decided
  (`atual` = current rule, `piloto` = a 6-month pilot with looser criteria)
- `movimentacao_mensal`: 12 months of inflows, salary, outflows, balances and overdraft days
- `bureau`: score, restrictions, debt with other lenders, recent credit checks, bureau history
- `parcelas`: due date, payment date and days late for every installment

`data/bureau_novos.csv` has the bureau results for the 2,000 new orders (in the hackathon they came
from a deliberately flaky API).

## What the model predicts (and why the label matters most)

Only approved loans have an outcome, and 75% of them were still running at the data cutoff
(2026-09-30). Labeling "defaulted by the cutoff" would reward recent loans just for being young. So
the label uses a **fixed performance window**, a common practice in credit risk:

> **bad** = any of the first 6 installments reached 90+ days late, counted only for loans old
> enough to show that before the cutoff (order date + 6 months + 90 days ≤ 2026-09-30).

That leaves **3,771 labeled loans, 354 bad (9.4%)**, 211 of them from the pilot (the only loans
the current rule would have denied).

## Features (34)

- **Numbers (25):** income, account age, the five bureau fields, loan amount, installment to income,
  installment plus other debts to income, salary to declared income, months of activity, average
  inflow, outflow to inflow, average and worst balance, months with a negative balance, months and
  recent days in overdraft, plus the six hidden-rule features below.
- **Categories (one-hot, 9):** employment type, term.
- Money columns go through a signed log first (a few large balances would squash everyone else),
  then min-max with the 1st and 99th percentiles **of the training set only**, clipped to [0, 1].
  The same numbers are saved in `artifacts/preprocess.json` and reused at prediction time.
- **Left out on purpose:** gender, marital status, age and ZIP code (sensitive, or a proxy for
  them), and profession (free text).

### Hidden-rule features (added after the hackathon)

After the event, the organizers showed how outcomes had been generated: a list of **hidden rules**
(only the names, not the formulas). I turned the ones that can be read from the data into features,
with my own definitions:

| Hidden rule | Feature |
|---|---|
| Disproportionate request | requested amount / declared income |
| Shell account | average inflow / declared income |
| Payment capacity | (average inflow − average outflow) / installment |
| Unstable income | coefficient of variation of the monthly inflow |
| Recent squeeze | balance in the last 3 months − balance before, / income; inflow last 3 months / average |

A real lender would not get this list, so treat it as domain knowledge from the client, not as
something the model discovered. The evaluation did not change: same split, same test loans, same
scoring. With seed 42 the MLP's best validation loss went from 0.2503 to 0.2459, and over six splits
its mean gain over the current rule went from +R$ 106k to +R$ 123k, better on all six.

## Models

| Model | What it is |
|---|---|
| Current rule | The four rules above, reproduced exactly (matches 100% of its historical decisions) |
| Dumb baseline | One cutoff on the bureau score, tuned on validation |
| Logistic regression | A **single neuron with sigmoid** in TensorFlow.js |
| MLP | Dense 32 ReLU → Dense 16 ReLU → Dense 1 sigmoid, L2 1e-3 |

Training details: Adam, binary cross-entropy, batch 64, early stopping on validation loss with the
best epoch's weights restored (written by hand: tfjs `earlyStopping` does not support
`restoreBestWeights` yet), seeded initializers and a seeded shuffle so runs repeat exactly. No class
weights: the decision uses expected profit, so the model should output honest probabilities and the
cutoff handles the imbalance.

### Embeddings and pgvector: deciding by similar clients

The MLP's second hidden layer has 16 neurons. Its output for a client is a **16-number vector**
(an embedding) that already summarizes what the network learned about risk, so clients who look
alike to the model end up close together. `npm run embed` stores the vectors of all 5,771 orders in
PostgreSQL with **pgvector** (table `ml.client_vectors`, HNSW index on L2 distance) and then:

- **Neighbors policy:** for each loan, take the k nearest *training* loans and look at their default
  rate; approve when it is below a cutoff. k (25, 50 or 100) and the cutoff are chosen on validation,
  like every other policy here (k = 100, cutoff 0.275 with seed 42). Test loans never see each other.
- **Explanation for the analyst:** every new order gets `similar_clients_default_rate`, the default
  rate of its 20 most similar labeled clients. Orders the MLP approves average 5.5%; the ones it
  denies, 31.2%.

Two pgvector details from building this: the HNSW index only looks at `ef_search` candidates
(default 40), fewer than k = 100, so the connection sets `hnsw.ef_search = 200` and
`hnsw.iterative_scan = relaxed_order`; and at 5,771 rows Postgres prefers an exact scan anyway. The
index is there for when the base grows.

**Decision:** approve when `p(default) < cutoff`, with the cutoff chosen on the validation set to
maximize profit. Back-of-the-envelope break-even: with ~26% of good payers paying late, a loan pays
off while `p(default)` is below ~17%; the tuned cutoffs land at 0.205 (logistic) and 0.24 (MLP). The model only
approves profiles the history has outcomes for (score ≥ 452, at most one restriction, income ≥ R$
1,550); outside that box it would be guessing.

**Split:** stratified random 60/20/20 by (bad, policy). A time split would be more realistic, but
here the pilot only ran from Oct 2025 to Mar 2026, so the training years would contain no client the
current rule denies, and the model would have to guess about all of them.

## Results

Test set: 756 loans never used for training or for choosing the cutoff, 72 defaults.

| Policy | AUC | Approved | Defaults (rate) | Profit (R$) | Gain vs current rule (R$) |
|---|---|---|---|---|---|
| Current rule | – | 720 | 66 (9.2%) | 219,798 | – |
| Approve everyone (what history approved) | – | 756 | 72 (9.5%) | 204,888 | −14,910 |
| Dumb baseline: score > 610 | 0.525 | 725 | 65 (9.0%) | 234,505 | +14,707 |
| Logistic regression, p < 0.205 | 0.704 | 682 | 44 (6.5%) | 344,524 | **+124,726** |
| MLP 32-16-1, p < 0.24 | 0.727 | 701 | 49 (7.0%) | 329,125 | **+109,327** |
| Logistic + counteroffer, p < 0.15 | 0.704 | 731 (98 reduced) | 57 (7.8%) | 321,271 | +101,473 |
| MLP + counteroffer, p < 0.13 | 0.727 | 714 (79 reduced) | 54 (7.6%) | 333,599 | +113,801 |
| Neighbors k=100 (pgvector), rate < 0.275 | 0.726 | 702 | 50 (7.1%) | 322,405 | +102,607 |

With 72 defaults, one split could be luck. Re-running the whole thing with six different split
seeds (`npm run seeds`, about 5 minutes; seeds 42 and 1 to 5):

| Model | Test AUC | Gain vs current rule (R$) |
|---|---|---|
| Dumb baseline (score) | 0.46 to 0.59 | −28k to +15k |
| Logistic regression | 0.70 to 0.77 (mean 0.74) | +96k to +167k (mean +132k) |
| MLP 32-16-1 | 0.70 to 0.78 (mean 0.75) | +95k to +160k (mean +123k) |
| Logistic + counteroffer | same model | +86k to +150k (mean +116k) |
| MLP + counteroffer | same model | +93k to +134k (mean +113k) |
| Neighbors k=100 (pgvector) | 0.70 to 0.78 (mean 0.74) | +97k to +171k (mean +128k) |

The per-split numbers are in `results/seeds.json`.

What the numbers say:

- **The model beats the current rule on every split**, by R$ 95k to R$ 167k on ~756 unseen loans
  (with seed 42: MLP +R$ 109k, +50%), mostly by declining loans the rule approves: of the 49
  rule-approved loans the MLP declines, 19 defaulted (39%, 4x the average).
- **The neural network does not beat a single neuron.** On 2,262 training rows of tabular data, the
  extra layers buy nothing (the logistic regression is slightly ahead on average gain, the MLP on
  AUC). The logistic regression is also easier to explain to a risk analyst, which counts in credit.
- **Deciding by similar clients works.** The neighbors policy (pgvector over the MLP's own
  embeddings) beat the MLP's direct prediction on 4 of 6 splits, mean +R$ 128k vs +R$ 123k. It is
  the network's representation plus a vote of the 100 most similar past loans, and it comes with an
  explanation an analyst can check ("these are the clients most like this one, and this is how they
  paid").
- **The bureau score alone barely ranks risk** (AUC 0.525) among approved loans: the current rule
  already filters on it, so what is left to learn is in the account activity and debt load.
- **Accuracy would have lied.** "Everyone pays" gets 90.5% accuracy and catches no defaults. The MLP
  at the default 0.5 threshold gets 91.7% and catches 9 of 72. That is why this repo reports AUC
  and profit instead.
- **Lending less did not pay, measured honestly.** The counteroffer lends the largest share
  (100/75/50/25%) whose predicted risk is below the cutoff. The model believes in it: halving the
  amount lowers the average predicted default from 8.5% to 6.2% (MLP). But history only shows the
  outcome of the amount actually lent, so a reduced loan keeps its observed outcome. Measured that
  way, the counteroffer loses on average (MLP +R$ 113k vs +R$ 123k) and wins on only 2 of the 12
  model/split pairs. Whether smaller loans really default less is a causal question this data
  cannot answer.
- **Pilot loans:** 36 test loans were approved by the pilot but would be denied by the current rule
  (16.7% default rate). The MLP approves 30 of them, and 6.7% of those defaulted.

### Is the loss too high?

The best validation loss is about 0.25. It looks high, but the reference is not 0: a model with no
information, always predicting the 9.4% default rate, scores 0.309 (the dashed line in the demo).
Defaults are noisy, so no model gets near 0 on this data. Before the hidden-rule features, five other
MLP setups (16-8, 64-32, lower learning rate, 10x L2) all landed between 0.250 and 0.255 on the same
split; none beat the 32-16 one. What moved the loss was better information, not a bigger network:
the hidden-rule features took the MLP to 0.2459. Pushing the training loss lower only makes the network memorize the training loans
(the validation loss starts rising, which is when early stopping kicks in).

### The 2,000 new orders

`npm run score` writes `output/decisions_new.csv`. The current rule approves 1,145 orders
(R$ 8.86M); the MLP policy approves 1,578 (R$ 11.33M), declines 85 the rule approves, and approves
518 the rule declines. There is no outcome for these orders here, so this is a suggestion, not a
result: those 518 approvals rest on ~200 labeled pilot loans. They, and every order within 0.02 of
the cutoff (544 orders in total), are flagged `review = true`: **the model suggests, the risk
analyst decides.**

## Limitations

- **Selection bias.** Outcomes exist only for approved loans. Clients denied by both policies were
  never observed, so their risk is extrapolated.
- **Small test set.** 72 defaults; a handful of loans moves the profit by tens of thousands.
- The label covers the first 6 installments; longer loans can still default later.
- The amount is the current rule's (30% of income). The counteroffer above tries a smaller amount,
  but its benefit cannot be measured without knowing how clients would pay a smaller loan.

## How to run

Requirements: Node.js 20+, Docker (or any PostgreSQL 16+ with the pgvector extension, where you
restore the dump).

```bash
npm install
cp .env.example .env          # DATABASE_URL for the container below
docker compose up -d          # Postgres 17 + pgvector on port 55432, restores data/fortuna_hackathon.dump
npm run db:setup              # creates schema ml (view + new-order bureau), prints sanity checks
npm test                      # metrics and encoding unit tests
npm run train                 # trains both models, picks cutoffs on validation -> artifacts/
npm run embed                 # client vectors -> pgvector, tunes the neighbors policy -> artifacts/knn.json
npm run evaluate              # test-set comparison -> results/metrics.json
npm run score                 # decisions for the 2,000 new orders -> output/decisions_new.csv
npm run seeds                 # the six-split comparison -> results/seeds.json (~4 min)
npm run ui                    # dashboard on http://localhost:3000 (PORT=3100 npm run ui to change it)
```

The dashboard only reads `results/*.json`: it replays the saved training history and shows the
test-set comparison, no database needed. The demo at the top replays the real output of
`npm run train`, `npm run embed` and `npm run evaluate` (time compressed) next to charts drawn from
`results/history.json` and `results/seeds.json`.

Pure `@tensorflow/tfjs` (no `tfjs-node`, which often fails to install on Windows): training both
models takes about 30 seconds on a laptop CPU.

## Repository map

| Path | What it is |
|---|---|
| `sql/ml_schema.sql` | View `ml.v_orders`: features, current rule, label |
| `src/features.js` | Encoding: signed log, min-max, one-hot, known-profile box |
| `src/model.js` | Logistic and MLP builders, training loop with early stopping, save/load without tfjs-node |
| `src/metrics.js` | AUC, KS, profit with the hackathon scoring, cutoff search |
| `src/train.js` / `evaluate.js` / `score.js` | The three steps |
| `src/embed.js` | Embeddings from the MLP, pgvector table and index, neighbors policy |
| `src/counteroffer.js` | Counteroffer: predicted risk at 100/75/50/25% of the amount |
| `src/server.js`, `web/index.html` | Dashboard (Chart.js) over the saved results |
| `artifacts/` | Trained models, normalization stats, split and cutoffs |
| `results/` | Training history, test metrics and the six-split comparison |

## Credits

Dataset and challenge: GOW Hackathon 2026 (Fortuna Crédito). Course: "AI and LLM Fundamentals for
Programmers" by Erick Wendel, in the AI Engineering postgraduate program (UNIPDS).
