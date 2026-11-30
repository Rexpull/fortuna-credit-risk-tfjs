# Fortuna credit risk with TensorFlow.js

Can a small neural network beat a fixed credit policy on real-looking lending data? This repo takes
the dataset from an internal hackathon (GOW Hackathon 2026, "Fortuna Crédito" challenge), trains a
default model with **TensorFlow.js in Node.js**, and measures it the way a lender would: in money,
on contracts the model never saw, against the rule that is in production today.

![npm run train with the validation-loss curves, then npm run evaluate with the gain of each policy over the current rule](docs/demo.gif)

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

## Features (28)

- **Numbers (19):** income, account age, the five bureau fields, loan amount, installment to income,
  installment plus other debts to income, salary to declared income, months of activity, average
  inflow, outflow to inflow, average and worst balance, months with a negative balance, months and
  recent days in overdraft.
- **Categories (one-hot, 9):** employment type, term.
- Money columns go through a signed log first (a few large balances would squash everyone else),
  then min-max with the 1st and 99th percentiles **of the training set only**, clipped to [0, 1].
  The same numbers are saved in `artifacts/preprocess.json` and reused at prediction time.
- **Left out on purpose:** gender, marital status, age and ZIP code (sensitive, or a proxy for
  them), and profession (free text).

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

**Decision:** approve when `p(default) < cutoff`, with the cutoff chosen on the validation set to
maximize profit. Back-of-the-envelope break-even: with ~26% of good payers paying late, a loan pays
off while `p(default)` is below ~17%; the tuned cutoffs land at 0.19 to 0.20. The model only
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
| Logistic regression, p < 0.20 | 0.697 | 672 | 44 (6.5%) | 324,169 | **+104,371** |
| MLP 32-16-1, p < 0.19 | 0.714 | 677 | 45 (6.6%) | 324,109 | **+104,311** |
| Logistic + counteroffer, p < 0.12 | 0.697 | 726 (130 reduced) | 58 (8.0%) | 303,371 | +83,573 |
| MLP + counteroffer, p < 0.10 | 0.714 | 711 (134 reduced) | 54 (7.6%) | 309,420 | +89,622 |

With 72 defaults, one split could be luck. Re-running the whole thing with six different split
seeds (`SEED=1 npm run train && SEED=1 npm run evaluate`, seeds 42 and 1 to 5):

| Model | Test AUC | Gain vs current rule (R$) |
|---|---|---|
| Dumb baseline (score) | 0.46 to 0.59 | −28k to +15k |
| Logistic regression | 0.70 to 0.77 (mean 0.74) | +81k to +157k (mean +119k) |
| MLP 32-16-1 | 0.69 to 0.76 (mean 0.73) | +88k to +144k (mean +106k) |
| Logistic + counteroffer | same model | +66k to +106k (mean +88k) |
| MLP + counteroffer | same model | +67k to +97k (mean +80k) |

The per-split numbers are in `results/seeds.json`.

What the numbers say:

- **The model beats the current rule on every split**, by R$ 81k to R$ 157k on ~756 unseen loans
  (with seed 42: +R$ 104k, +47%), mostly by declining loans the rule approves: of the 69
  rule-approved loans the MLP declines, 23 defaulted (33%, 3.5x the average).
- **The neural network does not beat a single neuron.** On 2,262 training rows of tabular data, the
  extra layers buy nothing (the logistic regression is even slightly ahead on average). It is also
  easier to explain to a risk analyst, which counts in credit.
- **The bureau score alone barely ranks risk** (AUC 0.525) among approved loans: the current rule
  already filters on it, so what is left to learn is in the account activity and debt load.
- **Accuracy would have lied.** "Everyone pays" gets 90.5% accuracy and catches no defaults. The MLP
  at the default 0.5 threshold gets 91.5% and catches 8 of 72. That is why this repo reports AUC
  and profit instead.
- **Lending less did not pay, measured honestly.** The counteroffer lends the largest share
  (100/75/50/25%) whose predicted risk is below the cutoff. The model believes in it: halving the
  amount lowers the average predicted default from 8.6% to 5.4%. But history only shows the outcome
  of the amount actually lent, so a reduced loan keeps its observed outcome. Measured that way, the
  counteroffer loses to plain approve/deny on all six splits. Whether smaller loans really default
  less is a causal question this data cannot answer.
- **Pilot loans:** 36 test loans were approved by the pilot but would be denied by the current rule
  (16.7% default rate). The MLP approves 26 of them, and 7.7% of those defaulted.

### Is the loss too high?

The best validation loss is about 0.25. It looks high, but the reference is not 0: a model with no
information, always predicting the 9.4% default rate, scores 0.309 (the dashed line in the demo).
Defaults are noisy, so no model gets near 0 on this data. On the same split, five other MLP setups
(16-8, 64-32, lower learning rate, 10x L2) all landed between 0.250 and 0.255; none beat the
current one. Pushing the training loss lower only makes the network memorize the training loans
(the validation loss starts rising, which is when early stopping kicks in).

### The 2,000 new orders

`npm run score` writes `output/decisions_new.csv`. The current rule approves 1,145 orders
(R$ 8.86M); the MLP policy approves 1,514 (R$ 10.69M), declines 114 the rule approves, and approves
483 the rule declines. There is no outcome for these orders here, so this is a suggestion, not a
result: those 483 approvals rest on ~200 labeled pilot loans. They, and every order within 0.02 of
the cutoff (531 orders in total), are flagged `review = true`: **the model suggests, the risk
analyst decides.**

## Limitations

- **Selection bias.** Outcomes exist only for approved loans. Clients denied by both policies were
  never observed, so their risk is extrapolated.
- **Small test set.** 72 defaults; a handful of loans moves the profit by tens of thousands.
- The label covers the first 6 installments; longer loans can still default later.
- The amount is the current rule's (30% of income). The counteroffer above tries a smaller amount,
  but its benefit cannot be measured without knowing how clients would pay a smaller loan.

## How to run

Requirements: Node.js 20+, Docker (or any PostgreSQL 16+ where you restore the dump).

```bash
npm install
cp .env.example .env          # DATABASE_URL for the container below
docker compose up -d          # Postgres 17 on port 55432, restores data/fortuna_hackathon.dump
npm run db:setup              # creates schema ml (view + new-order bureau), prints sanity checks
npm test                      # metrics and encoding unit tests
npm run train                 # trains both models, picks cutoffs on validation -> artifacts/
npm run evaluate              # test-set comparison -> results/metrics.json
npm run score                 # decisions for the 2,000 new orders -> output/decisions_new.csv
npm run ui                    # dashboard on http://localhost:3000 (PORT=3100 npm run ui to change it)
```

The dashboard only reads `results/*.json`: it replays the saved training history and shows the
test-set comparison, no database needed. The demo at the top replays the real output of
`npm run train` and `npm run evaluate` (time compressed) next to charts drawn from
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
| `src/counteroffer.js` | Counteroffer: predicted risk at 100/75/50/25% of the amount |
| `src/server.js`, `web/index.html` | Dashboard (Chart.js) over the saved results |
| `artifacts/` | Trained models, normalization stats, split and cutoffs |
| `results/` | Training history, test metrics and the six-split comparison |

## Credits

Dataset and challenge: GOW Hackathon 2026 (Fortuna Crédito). Course: "AI and LLM Fundamentals for
Programmers" by Erick Wendel, in the AI Engineering postgraduate program (UNIPDS).
