-- Nothing is negative, and what was sold is either kept or returned.
SELECT line_id
FROM fact_order_lines
WHERE sold_amount < 0 OR returned_amount < 0 OR net_amount < 0
   OR ABS(sold_amount - returned_amount - net_amount) > 0.001;
