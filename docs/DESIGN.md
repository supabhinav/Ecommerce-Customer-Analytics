# Design: product picks, live orders and campaigns

Three features that build on each other: live orders keep customer data current, the models
score it, and the planner turns the scores into a budgeted, testable campaign.

```mermaid
flowchart LR
  Shop[Shop or replay script] -->|POST /v1/orders + key| API
  API -->|store, then 202| Q[(Order queue, Postgres or SQLite)]
  Q --> W[Workers]
  H[(Order history)] --> W
  W -->|live features| Q
  Q --> FS[Feature store]
  B[(Batch features)] --> FS
  FS --> M[Churn and CLV models] --> D[Dashboard]
  L[(Cancellation ledger)] --> R[Product picks] --> D
  P[(Saved predictions)] --> C[Campaign planner] --> D
  L --> SQL[SQL star schema and checks] --> D
```

## Live orders

Features used to change only when everything was rebuilt. Now an order updates its customer
within seconds.

| Problem | What happens |
|---|---|
| The sender resends an order | The order id is unique, so it is stored once. Different contents under the same id get a 409 |
| The worker dies halfway | Its lease runs out after 60 seconds and another worker takes the order |
| An order always fails | It is retried with growing waits, then marked failed after 5 attempts. The rest carry on |
| Orders arrive out of order | Features are rebuilt from all of a customer's orders, not added to |
| Two workers handle one customer | Older results cannot overwrite newer ones |
| Several workers look for work at once | On Postgres each skips orders another has picked (`FOR UPDATE SKIP LOCKED`), so more workers means more speed |
| Two machines store one customer's orders at once | They take turns per customer. Otherwise a worker could see the second order but not the first, and mark both as done |
| The database is down | The API answers 503 and asks the sender to retry. Workers keep trying |
| Orders arrive too fast | Above 10,000 waiting, the API answers 429 and asks the sender to retry |
| Live and training features drift apart | Both use the same function. A test replays orders and compares every column |
| Someone without the key sends orders | 401. With no key configured, the endpoints are off |

**Measured** with `scripts/replay_orders.py` on one Windows laptop, API and worker in one
process, 8 senders and 1,000 orders: 82 orders/s accepted (typical 14 ms, 95th percentile
223 ms), 55 orders/s from sending to updated features, none lost. Updating customers in
batches rather than one at a time raised the second figure from about 9.

**Limits**
- The figures above are for SQLite, which suits one machine. For several, set
  `ORDERS_DATABASE_URL` to use Postgres. Both run the same tests.
- Postgres itself is one server here. Surviving its loss would need a replica.
- With many API copies the limit of 10,000 waiting orders is approximate.
- Cancellations are not accepted live. They are applied at the next batch rebuild.
- The saved predictions, product picks and campaign list also refresh only at a batch rebuild.
  Only single-customer scoring through the API uses live features.
- Models are not retrained on live orders.
- Order intake has its own key and is limited by queue length, not by requests per minute.

## Running it

`docker compose up --build` starts Postgres, the API, two workers and the dashboard. The CI
workflow does the same, then sends 3,000 orders, kills a worker partway through, restarts the
database, and fails unless all 3,000 orders are done.

**Measured** in that test on a GitHub runner, with Postgres and 16 senders: 343 orders/s accepted
(typical 39 ms, 95th percentile 92 ms). All 3,000 orders were done 67 seconds after the first.
Most of that was the 60-second lease on the killed worker's orders running out, so that the other
worker could take them. None were lost or failed.

## Who may call the API

| Problem | What happens |
|---|---|
| A stranger calls | 401. Only the health check is open, because Docker holds no key |
| One client's key leaks | Every client has its own named key, so only that one is replaced |
| One client sends too much | After 300 requests in a minute it gets a 429 saying when to retry. Others are unaffected |
| Someone guesses keys | Wrong keys count against the sender's address, never against a real client |
| Someone forgets to set keys | With `ENVIRONMENT=production` the API refuses to start. Elsewhere it stays open, for trying it out |
| A new endpoint is added without protection | A test asks the app for all its routes and fails if one answers without a key |

The limit is a token bucket: a full minute's allowance that refills steadily. A plain count per
minute would let twice the limit through around each new minute.

**Limits.** Counts are held in memory, so each API copy counts separately. A shared limit needs
Redis or similar. Keys identify programs, not people. Send them over HTTPS only.

## Is the model still right?

The dataset is finished, so monitoring is replayed. A churn model is trained on 15 September 2010
and then left alone. Every 30 days it is checked, and compared with a model retrained that day.

| | Never retrained | Retrained each time |
|---|---|---|
| Ranking (AUC), 10 September 2011 | 0.803 | 0.808 |
| Predicted leavers / actual, 14 December 2010 | 72% | 65% |

- **Retraining hardly mattered for ranking.** Over a year it never added more than 0.005.
- **Drift alone would have been a false alarm.** Several inputs passed the usual limit for a large
  change while the ranking held up. So input drift is shown, but does not trigger action by itself.
- **The season is the real weakness.** After Christmas more customers go quiet than predicted, and
  retraining did not fix that. Use the ranking, and treat the number of leavers as approximate.

A check needs action when the scores drift past 0.25, AUC falls by more than 0.04, or the number of
leavers is wrong by more than 30%. These are rules of thumb set beforehand. None was reached.

**Limits.** Accuracy is only known 90 days later. The checks cover churn, not CLV, and nothing is
sent to anyone: they run with each rebuild.

## Comparing training runs

Each training is recorded in MLflow, with a run inside it for every model that was tried and its
settings, scores and dataset version. The API does not depend on MLflow. It reads
`model_registry.json`, which is reviewed and committed with the model files.

## SQL reports

Cleaned orders are loaded into a star schema: `fact_orders` and `fact_order_lines`, with date,
customer and product dimensions. Nine queries each answer one business question.

- **Trusted before it is shown.** Four check queries must return no rows, or the build stops.
  They cover totals matching the source, missing links, impossible amounts and order numbering.
- **Verified twice.** Revenue, cohorts and returns are also calculated separately in Python, and
  tests compare the two.
- **One set of SQL.** It runs on SQLite with no setup, or on Postgres with `WAREHOUSE_URL`.
- The dashboard reads saved answers, so nobody waits for a query. They refresh at a batch rebuild.

What the answers mean for the business is in [INSIGHTS.md](INSIGHTS.md).

## Product picks

Products are similar when the same customers buy both. Picks are the products most similar to
a customer's purchases, with recent purchases counting more.

Hit rate: of customers who bought something new in the next 90 days, the share who bought at
least one of their 10 picks.

| | Earlier cutoffs (mean of 4) | Final cutoff |
|---|---|---|
| **Product picks** | **42%** | **37.9%** |
| Best sellers | 31% | 29.7% |

The method was chosen on the earlier cutoffs from nine variants. It suggests 27% of products
on sale, against 3% for best sellers. Customers never saw these picks, so this shows
prediction, not extra sales. That needs an experiment.

## Campaign planner

Expected profit of contacting a customer = extra orders x usual order x margin, minus the
contact and the discount. The discount is also paid to people who would have ordered anyway,
which is why targeting the biggest spenders loses money.

- **One usual order** is the value of winning someone back. In past data, at-risk customers who
  returned spent 1.3 to 1.7 times that, so it is cautious.
- **The win-back rate is an assumption.** The data has no past campaigns. The planner shows the
  rate at which the campaign breaks even, and keeps a random 20% uncontacted to measure it.
- It also says whether the campaign is large enough for that test to work. At the default
  settings it is not, and the page says so.
