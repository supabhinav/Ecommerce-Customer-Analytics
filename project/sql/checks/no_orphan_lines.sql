-- Every line needs its customer, product and date, or joins would drop revenue.
SELECT lines.line_id
FROM fact_order_lines AS lines
LEFT JOIN dim_customer AS customers ON customers.customer_id = lines.customer_id
LEFT JOIN dim_product AS products ON products.stock_code = lines.stock_code
LEFT JOIN dim_date AS days ON days.order_date = lines.order_date
WHERE customers.customer_id IS NULL OR products.stock_code IS NULL OR days.order_date IS NULL;
