# Design: product picks, live orders and campaigns

Three features that build on each other: live orders keep customer data current, the models
score it, and the planner turns the scores into a budgeted, testable campaign.

```mermaid
flowchart LR
  Shop[Shop or replay script] -->|POST /v1/orders + key| API
  API -->|store, then 202| Q[(Order queue, SQLite)]
  Q --> W[Worker]
  H[(Order history)] --> W
  W -->|live features| Q
  Q --> FS[Feature store]
  B[(Batch features)] --> FS
  FS --> M[Churn and CLV models] --> D[Dashboard]
  L[(Cancellation ledger)] --> R[Product picks] --> D
  P[(Saved predictions)] --> C[Campaign planner] --> D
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
| Orders arrive too fast | Above 10,000 waiting, the API answers 429 and asks the sender to retry |
| Live and training features drift apart | Both use the same function. A test replays orders and compares every column |
| Someone without the key sends orders | 401. With no key configured, the endpoints are off |

**Measured** with `scripts/replay_orders.py` on one Windows laptop, API and worker in one
process, 8 senders and 1,000 orders: 82 orders/s accepted (typical 14 ms, 95th percentile
223 ms), 55 orders/s from sending to updated features, none lost. Updating customers in
batches rather than one at a time raised the second figure from about 9.

**Limits**
- SQLite suits one machine. Several would need Postgres or Redis Streams behind the same methods.
- Cancellations are not accepted live. They are applied at the next batch rebuild.
- The saved predictions, product picks and campaign list also refresh only at a batch rebuild.
  Only single-customer scoring through the API uses live features.
- Models are not retrained on live orders.
- The API key covers order intake only. The read endpoints are open, as before, so do not put
  the API on the public internet without protecting them.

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
