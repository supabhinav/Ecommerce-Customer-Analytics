-- Title: Products that earn their place
-- Question: How many products bring in most of the revenue?
-- Chart: class, products
WITH sales AS (
    SELECT stock_code, SUM(net_amount) AS revenue
    FROM fact_order_lines
    GROUP BY stock_code
),
running AS (
    SELECT revenue,
           (SUM(revenue) OVER (ORDER BY revenue DESC, stock_code) - revenue)
               / SUM(revenue) OVER () AS share_before
    FROM sales
    WHERE revenue > 0
),
classed AS (
    SELECT revenue, CASE WHEN share_before < 0.8 THEN 'A: first 80% of revenue'
                         WHEN share_before < 0.95 THEN 'B: next 15%'
                         ELSE 'C: last 5%' END AS class
    FROM running
)
SELECT class, COUNT(*) AS products, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS share_of_products,
       SUM(revenue) AS revenue
FROM classed
GROUP BY class
ORDER BY class;
