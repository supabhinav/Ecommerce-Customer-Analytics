-- Descriptions and countries change over time; keep the latest of each.
INSERT INTO dim_product (stock_code, description)
SELECT stock_code, description
FROM (
    SELECT stock_code, description,
           ROW_NUMBER() OVER (PARTITION BY stock_code ORDER BY line_id DESC) AS newest
    FROM stg_order_lines
) AS ranked
WHERE newest = 1;

INSERT INTO dim_customer (customer_id, country, cohort_month_index)
SELECT ranked.customer_id, ranked.country, joined.cohort_month_index
FROM (
    SELECT customer_id, country,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY line_id DESC) AS newest
    FROM stg_order_lines
) AS ranked
LEFT JOIN (
    SELECT lines.customer_id, MIN(days.month_index) AS cohort_month_index
    FROM stg_order_lines AS lines
    JOIN dim_date AS days ON days.order_date = lines.order_date
    WHERE lines.days_to_cancel IS NULL
    GROUP BY lines.customer_id
) AS joined ON joined.customer_id = ranked.customer_id
WHERE ranked.newest = 1;

-- Cancelled within a day is a correction, not a return, and was never really a sale.
INSERT INTO fact_order_lines
SELECT line_id, invoice, customer_id, stock_code, order_date,
       CASE WHEN days_to_cancel <= 1 THEN 0 ELSE amount END,
       CASE WHEN days_to_cancel > 1 THEN amount ELSE 0 END,
       CASE WHEN days_to_cancel IS NULL THEN amount ELSE 0 END
FROM stg_order_lines;

INSERT INTO fact_orders
WITH orders AS (
    SELECT lines.invoice, lines.customer_id, MIN(lines.order_date) AS order_date,
           MIN(lines.line_id) AS first_line, SUM(lines.amount) AS net_amount
    FROM stg_order_lines AS lines
    WHERE lines.days_to_cancel IS NULL
    GROUP BY lines.invoice, lines.customer_id
)
SELECT orders.invoice, orders.customer_id, orders.order_date, orders.net_amount,
       ROW_NUMBER() OVER by_customer,
       days.day_number - LAG(days.day_number) OVER by_customer
FROM orders
JOIN dim_date AS days ON days.order_date = orders.order_date
WINDOW by_customer AS (PARTITION BY orders.customer_id ORDER BY orders.first_line);

CREATE INDEX fact_orders_customer ON fact_orders (customer_id);
CREATE INDEX fact_order_lines_product ON fact_order_lines (stock_code);
CREATE INDEX fact_order_lines_invoice ON fact_order_lines (invoice);
