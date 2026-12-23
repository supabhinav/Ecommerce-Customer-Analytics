-- Title: Bought together
-- Question: Which products share a basket far more often than chance?
WITH popular AS (
    SELECT stock_code, COUNT(DISTINCT invoice) AS orders
    FROM fact_order_lines
    WHERE net_amount > 0
    GROUP BY stock_code
    ORDER BY orders DESC, stock_code
    LIMIT 300
),
baskets AS (
    SELECT DISTINCT lines.invoice, lines.stock_code
    FROM fact_order_lines AS lines
    JOIN popular ON popular.stock_code = lines.stock_code
    WHERE lines.net_amount > 0
),
pairs AS (
    SELECT one.stock_code AS first_code, two.stock_code AS second_code, COUNT(*) AS together
    FROM baskets AS one
    JOIN baskets AS two ON two.invoice = one.invoice AND two.stock_code > one.stock_code
    GROUP BY one.stock_code, two.stock_code
    HAVING COUNT(*) >= 100
),
total AS (
    SELECT COUNT(*) AS orders FROM fact_orders
)
SELECT first_product.description AS product, second_product.description AS bought_with,
       pairs.together AS orders_with_both,
       pairs.together * 1.0 / first_sales.orders AS share_of_product_orders,
       pairs.together * 1.0 * total.orders / first_sales.orders / second_sales.orders
           AS times_more_than_chance
FROM pairs
JOIN popular AS first_sales ON first_sales.stock_code = pairs.first_code
JOIN popular AS second_sales ON second_sales.stock_code = pairs.second_code
JOIN dim_product AS first_product ON first_product.stock_code = pairs.first_code
JOIN dim_product AS second_product ON second_product.stock_code = pairs.second_code
CROSS JOIN total
ORDER BY times_more_than_chance DESC, pairs.first_code, pairs.second_code
LIMIT 25;
