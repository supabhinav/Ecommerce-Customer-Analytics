-- Net revenue must be the same in the source, the lines and the orders.
WITH totals AS (
    SELECT (SELECT SUM(amount) FROM stg_order_lines WHERE days_to_cancel IS NULL) AS source,
           (SELECT SUM(net_amount) FROM fact_order_lines) AS lines,
           (SELECT SUM(net_amount) FROM fact_orders) AS orders
)
SELECT * FROM totals WHERE ABS(source - lines) > 0.01 OR ABS(source - orders) > 0.01;
