-- Title: Dependence on top customers
-- Question: How much revenue comes from the biggest customers?
-- Chart: customer_tenth, share_of_revenue
WITH spend AS (
    SELECT customer_id, SUM(net_amount) AS revenue
    FROM fact_orders
    GROUP BY customer_id
),
tenths AS (
    SELECT revenue, NTILE(10) OVER (ORDER BY revenue DESC, customer_id) AS customer_tenth
    FROM spend
)
SELECT customer_tenth, COUNT(*) AS customers, SUM(revenue) AS revenue,
       SUM(revenue) / SUM(SUM(revenue)) OVER () AS share_of_revenue,
       SUM(SUM(revenue)) OVER (ORDER BY customer_tenth) / SUM(SUM(revenue)) OVER ()
           AS running_share
FROM tenths
GROUP BY customer_tenth
ORDER BY customer_tenth;
