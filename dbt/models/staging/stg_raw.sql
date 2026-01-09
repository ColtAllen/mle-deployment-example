{{
    config(
        materialized='view',
        schema='staging'
    )
}}

/*
    Staging model for raw customer groups data.

    This model:
    1. Sources from bq_code_challenge.bq_raw
    2. Casts INT64 columns to FLOAT64 (except ID, target, and categorical features)
    3. Preserves LOAD_TIMESTAMP for batch identification
    4. Adds row modification tracking columns for downstream imputation
*/

WITH source AS (
    SELECT *
    FROM {{ source('bq_code_challenge', 'bq_raw') }}
),

cleaned AS (
    SELECT
        -- Primary key (keep as INT64)
        CAST(ID AS INT64) AS ID,

        -- Batch identifier
        LOAD_TIMESTAMP,

        -- Group 1 pre-campaign features (g1_1 to g1_20) - cast to FLOAT64
        CAST(g1_1 AS FLOAT64) AS g1_1,
        CAST(g1_2 AS FLOAT64) AS g1_2,
        CAST(g1_3 AS FLOAT64) AS g1_3,
        CAST(g1_4 AS FLOAT64) AS g1_4,
        CAST(g1_5 AS FLOAT64) AS g1_5,
        CAST(g1_6 AS FLOAT64) AS g1_6,
        CAST(g1_7 AS FLOAT64) AS g1_7,
        CAST(g1_8 AS FLOAT64) AS g1_8,
        CAST(g1_9 AS FLOAT64) AS g1_9,
        CAST(g1_10 AS FLOAT64) AS g1_10,
        CAST(g1_11 AS FLOAT64) AS g1_11,
        CAST(g1_12 AS FLOAT64) AS g1_12,
        CAST(g1_13 AS FLOAT64) AS g1_13,
        CAST(g1_14 AS FLOAT64) AS g1_14,
        CAST(g1_15 AS FLOAT64) AS g1_15,
        CAST(g1_16 AS FLOAT64) AS g1_16,
        CAST(g1_17 AS FLOAT64) AS g1_17,
        CAST(g1_18 AS FLOAT64) AS g1_18,
        CAST(g1_19 AS FLOAT64) AS g1_19,
        CAST(g1_20 AS FLOAT64) AS g1_20,

        -- Group 1 post-campaign feature
        CAST(g1_21 AS FLOAT64) AS g1_21,

        -- Group 2 pre-campaign features (g2_1 to g2_20) - cast to FLOAT64
        CAST(g2_1 AS FLOAT64) AS g2_1,
        CAST(g2_2 AS FLOAT64) AS g2_2,
        CAST(g2_3 AS FLOAT64) AS g2_3,
        CAST(g2_4 AS FLOAT64) AS g2_4,
        CAST(g2_5 AS FLOAT64) AS g2_5,
        CAST(g2_6 AS FLOAT64) AS g2_6,
        CAST(g2_7 AS FLOAT64) AS g2_7,
        CAST(g2_8 AS FLOAT64) AS g2_8,
        CAST(g2_9 AS FLOAT64) AS g2_9,
        CAST(g2_10 AS FLOAT64) AS g2_10,
        CAST(g2_11 AS FLOAT64) AS g2_11,
        CAST(g2_12 AS FLOAT64) AS g2_12,
        CAST(g2_13 AS FLOAT64) AS g2_13,
        CAST(g2_14 AS FLOAT64) AS g2_14,
        CAST(g2_15 AS FLOAT64) AS g2_15,
        CAST(g2_16 AS FLOAT64) AS g2_16,
        CAST(g2_17 AS FLOAT64) AS g2_17,
        CAST(g2_18 AS FLOAT64) AS g2_18,
        CAST(g2_19 AS FLOAT64) AS g2_19,
        CAST(g2_20 AS FLOAT64) AS g2_20,

        -- Group 2 post-campaign feature
        CAST(g2_21 AS FLOAT64) AS g2_21,

        -- Comparison pre-campaign features (c_1 to c_27)
        CAST(c_1 AS FLOAT64) AS c_1,
        CAST(c_2 AS FLOAT64) AS c_2,
        CAST(c_3 AS FLOAT64) AS c_3,
        CAST(c_4 AS FLOAT64) AS c_4,
        CAST(c_5 AS INT64) AS c_5,   -- Categorical (keep as INT64)
        CAST(c_6 AS INT64) AS c_6,   -- Categorical (keep as INT64)
        CAST(c_7 AS INT64) AS c_7,   -- Categorical (keep as INT64)
        CAST(c_8 AS INT64) AS c_8,   -- Categorical (keep as INT64)
        CAST(c_9 AS FLOAT64) AS c_9,
        CAST(c_10 AS FLOAT64) AS c_10,
        CAST(c_11 AS FLOAT64) AS c_11,
        CAST(c_12 AS FLOAT64) AS c_12,
        CAST(c_13 AS FLOAT64) AS c_13,
        CAST(c_14 AS FLOAT64) AS c_14,
        CAST(c_15 AS FLOAT64) AS c_15,
        CAST(c_16 AS FLOAT64) AS c_16,
        CAST(c_17 AS FLOAT64) AS c_17,
        CAST(c_18 AS FLOAT64) AS c_18,
        CAST(c_19 AS FLOAT64) AS c_19,
        CAST(c_20 AS FLOAT64) AS c_20,
        CAST(c_21 AS FLOAT64) AS c_21,
        CAST(c_22 AS FLOAT64) AS c_22,
        CAST(c_23 AS FLOAT64) AS c_23,
        CAST(c_24 AS INT64) AS c_24,  -- Categorical (keep as INT64)
        CAST(c_25 AS FLOAT64) AS c_25,
        CAST(c_26 AS FLOAT64) AS c_26,
        CAST(c_27 AS FLOAT64) AS c_27,

        -- Comparison post-campaign feature
        CAST(c_28 AS FLOAT64) AS c_28,

        -- Target variable (keep as INT64)
        CAST(target AS INT64) AS target,

        -- Row modification tracking (set in downstream mart models)
        CAST(NULL AS BOOL) AS row_modified,
        CAST(NULL AS STRING) AS modification_type

    FROM source
)

SELECT * FROM cleaned
