-- Title: What changed since last year
-- Question: Did growth come from new customers, or from existing ones spending more?
-- Chart: movement, revenue_change
WITH latest AS (
    SELECT MAX(month_index) AS month_index FROM dim_date WHERE is_complete_month = 1
),
spend AS (
    SELECT orders.customer_id,
           SUM(CASE WHEN days.month_index <= latest.month_index - 12
                    THEN orders.net_amount ELSE 0 END) AS last_year,
           SUM(CASE WHEN days.month_index > latest.month_index - 12
                    THEN orders.net_amount ELSE 0 END) AS this_year
    FROM fact_orders AS orders
    JOIN dim_date AS days ON days.order_date = orders.order_date
    CROSS JOIN latest
    WHERE days.month_index > latest.month_index - 24
      AND days.month_index <= latest.month_index
    GROUP BY orders.customer_id
),
labelled AS (
    SELECT last_year, this_year,
           CASE WHEN last_year = 0 THEN 'New this year'
                WHEN this_year = 0 THEN 'Stopped buying'
                WHEN this_year >= last_year THEN 'Stayed, spent more'
                ELSE 'Stayed, spent less' END AS movement
    FROM spend
)
SELECT movement, COUNT(*) AS customers, SUM(last_year) AS last_year,
       SUM(this_year) AS this_year, SUM(this_year - last_year) AS revenue_change
FROM labelled
GROUP BY movement
ORDER BY revenue_change DESC;
