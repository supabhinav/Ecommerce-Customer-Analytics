-- Title: Cohort retention
-- Question: What share of each month's new customers buy again in later months?
WITH latest AS (
    SELECT MAX(month_index) AS month_index FROM dim_date WHERE is_complete_month = 1
),
sizes AS (
    SELECT cohort_month_index, COUNT(*) AS cohort_size
    FROM dim_customer
    GROUP BY cohort_month_index
),
active AS (
    SELECT customers.cohort_month_index,
           days.month_index - customers.cohort_month_index AS months_since,
           COUNT(DISTINCT orders.customer_id) AS customers, SUM(orders.net_amount) AS revenue
    FROM fact_orders AS orders
    JOIN dim_customer AS customers ON customers.customer_id = orders.customer_id
    JOIN dim_date AS days ON days.order_date = orders.order_date
    CROSS JOIN latest
    WHERE days.month_index <= latest.month_index
    GROUP BY customers.cohort_month_index, days.month_index
),
months AS (
    SELECT DISTINCT month_index, month_start FROM dim_date
)
SELECT months.month_start AS cohort, active.months_since, sizes.cohort_size, active.customers,
       active.customers * 1.0 / sizes.cohort_size AS retention,
       SUM(active.revenue) OVER (
           PARTITION BY active.cohort_month_index ORDER BY active.months_since
       ) AS revenue_to_date
FROM active
JOIN sizes ON sizes.cohort_month_index = active.cohort_month_index
JOIN months ON months.month_index = active.cohort_month_index
ORDER BY active.cohort_month_index, active.months_since;
