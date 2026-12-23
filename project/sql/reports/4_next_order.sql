-- Title: From one order to the next
-- Question: After which order do customers become likely to come back?
-- Chart: order_number, share_ordering_again
WITH ranked AS (
    SELECT order_number, days_since_previous,
           ROW_NUMBER() OVER (PARTITION BY order_number ORDER BY days_since_previous) AS place,
           COUNT(*) OVER (PARTITION BY order_number) AS customers
    FROM fact_orders
),
steps AS (
    SELECT order_number, MAX(customers) AS customers,
           -- The middle value, or the average of the middle two.
           AVG(CASE WHEN place IN ((customers + 1) / 2, (customers + 2) / 2)
                    THEN days_since_previous END) AS median_days
    FROM ranked
    GROUP BY order_number
)
SELECT this_step.order_number, this_step.customers,
       COALESCE(next_step.customers, 0) * 1.0 / this_step.customers AS share_ordering_again,
       next_step.median_days AS median_days_to_next
FROM steps AS this_step
LEFT JOIN steps AS next_step ON next_step.order_number = this_step.order_number + 1
WHERE this_step.order_number <= 10
ORDER BY this_step.order_number;
