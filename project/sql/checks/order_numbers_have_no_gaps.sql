-- A customer's orders must be numbered 1, 2, 3 and never go back in time.
SELECT customer_id
FROM fact_orders
GROUP BY customer_id
HAVING MAX(order_number) <> COUNT(*) OR MIN(order_number) <> 1 OR MIN(days_since_previous) < 0;
