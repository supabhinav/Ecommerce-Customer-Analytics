-- Title: Markets
-- Question: Which countries outside the UK matter most, and are they growing?
-- Chart: country, this_year
WITH latest AS (
    SELECT MAX(month_index) AS month_index FROM dim_date WHERE is_complete_month = 1
),
yearly AS (
    SELECT customers.country,
           SUM(CASE WHEN days.month_index <= latest.month_index - 12
                    THEN orders.net_amount ELSE 0 END) AS last_year,
           SUM(CASE WHEN days.month_index > latest.month_index - 12
                    THEN orders.net_amount ELSE 0 END) AS this_year,
           COUNT(DISTINCT orders.customer_id) AS customers,
           AVG(orders.net_amount) AS average_order
    FROM fact_orders AS orders
    JOIN dim_customer AS customers ON customers.customer_id = orders.customer_id
    JOIN dim_date AS days ON days.order_date = orders.order_date
    CROSS JOIN latest
    WHERE days.month_index > latest.month_index - 24
      AND days.month_index <= latest.month_index
    GROUP BY customers.country
)
SELECT RANK() OVER (ORDER BY this_year DESC) AS place, country, customers, last_year,
       this_year, this_year / NULLIF(last_year, 0) - 1 AS growth, average_order
FROM yearly
WHERE country <> 'United Kingdom'
ORDER BY place, country
LIMIT 10;
