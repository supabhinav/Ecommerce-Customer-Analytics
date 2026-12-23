# What the data says

An online gift retailer, mostly selling to other businesses. December 2009 to December 2011:
5,839 customers and £16.4M of revenue after cancellations. Every figure comes from a query in
[`project/sql/reports`](../project/sql/reports), shown on the **SQL Reports** page.

"This year" is December 2010 to November 2011. "Last year" is the 12 months before.

## 1. Revenue fell 2.3%, and new customers hid a bigger problem

| Customers | Number | Change in revenue |
|---|---|---|
| Stayed and spent more | 1,113 | +£1.52M |
| New this year | 1,586 | +£1.37M |
| Stopped buying | 1,528 | -£1.03M |
| Stayed but spent less | 1,585 | **-£2.05M** |

More was lost from customers who stayed and cut back than from those who left. A churn model
alone misses them, because they are still buying.

**Do:** alert the sales team when a regular customer's spending falls well below their usual
level, not only when they go quiet.

The year had two halves: December to April was 15% down, May to November 5% up.

## 2. The first repeat order is the hardest to win

72% of customers order a second time, and 87% of those with eight orders come back for a ninth.
Half of the customers who return do so within 57 days.

**Do:** contact first-time customers before about day 57, not months later.

## 3. A tenth of customers bring in 63% of revenue

The top 584 customers account for £10.3M. The bottom half brings in 7%.

**Do:** give the top tenth named account managers. Use automated email for the bottom half.

## 4. Half the range earns 5% of revenue

1,018 products (22%) make 80% of revenue. The last 2,379 (52%) make 5%.

**Do:** review those 2,379 for removal, keeping any that top customers buy with other things.

## 5. Shoppers buy sets, one piece at a time

Paper cups and matching plates share a basket 41 times more often than chance. The same goes
for teacups, candles and drawer knobs in different colours.

**Do:** offer matching sets, and show the rest of the set on each product page.

## 6. France and Australia are growing, Ireland depends on three customers

France grew 57% to £175,000 across 92 customers. Australia grew fourfold to £138,000, but from
only 15 customers. Ireland fell 25%, and has just three customers.

**Do:** put new marketing into France first, where growth does not depend on a few buyers.

## 7. Most returns are ordinary, a few are one-off

The cake stand returned £13,500, but that is only 5% of its sales, across 181 customers. The
silver angels T-light holder returned 28% of sales, but from three customers.

**Do:** check quality where many customers return a product, such as White Cherry Lights (26%
returned, 84 customers). Handle bulk returns by speaking to the buyer.

## Limits

- These are patterns, not proof of cause. The actions above need testing.
- There is no cost data, so revenue is not profit.
- Customers in the first months may have bought before the data starts, so "first order" can
  mean the first one on record.
- Recent customers have had less time to reorder, so repeat rates are slightly understated.
- Rows without a customer number, about a fifth of the raw data, are left out.
