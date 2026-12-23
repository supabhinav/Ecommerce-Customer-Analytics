-- Title: Products that come back
-- Question: Which products lose the most money to returns?
-- Chart: product, returned
SELECT products.description AS product, SUM(lines.sold_amount) AS sold,
       SUM(lines.returned_amount) AS returned,
       SUM(lines.returned_amount) / SUM(lines.sold_amount) AS return_rate,
       COUNT(DISTINCT CASE WHEN lines.returned_amount > 0 THEN lines.customer_id END)
           AS customers_returning
FROM fact_order_lines AS lines
JOIN dim_product AS products ON products.stock_code = lines.stock_code
GROUP BY products.stock_code, products.description
HAVING SUM(lines.returned_amount) > 0
ORDER BY returned DESC, products.stock_code
LIMIT 15;
