{{
    config(
        materialized='table',
        schema='marts'
    )
}}

/*
    Mart model for pre-campaign features used in model training.

    This model:
    1. Selects only pre-campaign features (67 total)
    2. Excludes spurious data rows
    3. Provides clean feature set for ML training

    Features:
    - g1_1 to g1_20: Group 1 pre-campaign features (20)
    - g2_1 to g2_20: Group 2 pre-campaign features (20)
    - c_1 to c_27: Comparison pre-campaign features (27)

    Categorical features: c_5, c_6, c_7, c_8, c_24
*/

WITH staged AS (
    SELECT *
    FROM {{ ref('stg_customer_groups') }}
    WHERE is_spurious = FALSE
),

features AS (
    SELECT
        -- Primary key
        comparison_id,

        -- Group 1 pre-campaign features (20)
        g1_1,
        g1_2,
        g1_3,
        g1_4,
        g1_5,
        g1_6,
        g1_7,
        g1_8,
        g1_9,
        g1_10,
        g1_11,
        g1_12,
        g1_13,
        g1_14,
        g1_15,
        g1_16,
        g1_17,
        g1_18,
        g1_19,
        g1_20,

        -- Group 2 pre-campaign features (20)
        g2_1,
        g2_2,
        g2_3,
        g2_4,
        g2_5,
        g2_6,
        g2_7,
        g2_8,
        g2_9,
        g2_10,
        g2_11,
        g2_12,
        g2_13,
        g2_14,
        g2_15,
        g2_16,
        g2_17,
        g2_18,
        g2_19,
        g2_20,

        -- Comparison pre-campaign features (27)
        -- Continuous features
        c_1,
        c_2,
        c_3,
        c_4,
        c_5,   -- Categorical
        c_6,   -- Categorical
        c_7,   -- Categorical
        c_8,   -- Categorical
        c_9,
        c_10,
        c_11,
        c_12,
        c_13,
        c_14,
        c_15,
        c_16,
        c_17,
        c_18,
        c_19,
        c_20,
        c_21,
        c_22,
        c_23,
        c_24,  -- Categorical
        c_25,
        c_26,
        c_27,

        -- Metadata
        run_timestamp

    FROM staged
)

SELECT * FROM features
