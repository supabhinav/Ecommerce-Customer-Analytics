-- Star schema: one fact table per grain, and a dimension for each way to slice it.
DROP TABLE IF EXISTS fact_orders;
DROP TABLE IF EXISTS fact_order_lines;
DROP TABLE IF EXISTS dim_customer;
DROP TABLE IF EXISTS dim_product;
DROP TABLE IF EXISTS dim_date;
DROP TABLE IF EXISTS stg_order_lines;

-- Cleaned order lines, exactly as loaded. line_id follows time order.
CREATE TABLE stg_order_lines (
    line_id        BIGINT PRIMARY KEY,
    invoice        TEXT NOT NULL,
    stock_code     TEXT NOT NULL,
    description    TEXT,
    quantity       DOUBLE PRECISION NOT NULL,
    order_date     DATE NOT NULL,
    customer_id    BIGINT NOT NULL,
    country        TEXT NOT NULL,
    amount         DOUBLE PRECISION NOT NULL,
    days_to_cancel DOUBLE PRECISION            -- Empty when the sale stood.
);

-- One row per calendar day. Months are numbered so they can be subtracted.
CREATE TABLE dim_date (
    order_date        DATE PRIMARY KEY,
    day_number        INTEGER NOT NULL,
    month_index       INTEGER NOT NULL,
    month_start       DATE NOT NULL,
    is_complete_month INTEGER NOT NULL
);

CREATE TABLE dim_product (
    stock_code  TEXT PRIMARY KEY,
    description TEXT
);

CREATE TABLE dim_customer (
    customer_id        BIGINT PRIMARY KEY,
    country            TEXT NOT NULL,
    cohort_month_index INTEGER                 -- Empty if every order was cancelled.
);

-- One row per order line, split by what became of it.
CREATE TABLE fact_order_lines (
    line_id         BIGINT PRIMARY KEY,
    invoice         TEXT NOT NULL,
    customer_id     BIGINT NOT NULL REFERENCES dim_customer (customer_id),
    stock_code      TEXT NOT NULL REFERENCES dim_product (stock_code),
    order_date      DATE NOT NULL REFERENCES dim_date (order_date),
    sold_amount     DOUBLE PRECISION NOT NULL, -- Leaves out orders corrected within a day.
    returned_amount DOUBLE PRECISION NOT NULL,
    net_amount      DOUBLE PRECISION NOT NULL
);

-- One row per order that stood, numbered within its customer.
CREATE TABLE fact_orders (
    invoice             TEXT PRIMARY KEY,
    customer_id         BIGINT NOT NULL REFERENCES dim_customer (customer_id),
    order_date          DATE NOT NULL REFERENCES dim_date (order_date),
    net_amount          DOUBLE PRECISION NOT NULL,
    order_number        INTEGER NOT NULL,
    days_since_previous INTEGER                -- Empty for a first order.
);
