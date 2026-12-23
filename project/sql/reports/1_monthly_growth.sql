-- Title: Monthly growth
-- Question: Is revenue growing compared with the same month last year?
-- Chart: month, revenue
WITH monthly AS (
    SELECT days.month_index, days.month_start, SUM(orders.net_amount) AS revenue,
           COUNT(*) AS orders, COUNT(DISTINCT orders.customer_id) AS customers
    FROM fact_orders AS orders
    JOIN dim_date AS days ON days.order_date = orders.order_date
    WHERE days.is_complete_month = 1
    GROUP BY days.month_index, days.month_start
)
SELECT this_month.month_start AS month, this_month.revenue, this_month.orders,
       this_month.customers, this_month.revenue / this_month.orders AS average_order,
       this_month.revenue / last_year.revenue - 1 AS growth_on_last_year,
       SUM(this_month.revenue) OVER (
           ORDER BY this_month.month_index ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
       ) / COUNT(*) OVER (
           ORDER BY this_month.month_index ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
       ) AS three_month_average
FROM monthly AS this_month
LEFT JOIN monthly AS last_year ON last_year.month_index = this_month.month_index - 12
ORDER BY this_month.month_index;
