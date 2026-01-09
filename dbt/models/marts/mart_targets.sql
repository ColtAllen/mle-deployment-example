{{
    config(
        materialized='table',
        schema='marts'
    )
}}

/*
    Mart model for target variable and post-campaign features.

    This model:
    1. Selects target variable and post-campaign features
    2. Provides clean target set for ML training

    Columns:
    - ID: Primary key
    - target: Classification label (0=neither, 1=group1, 2=group2)
    - g1_21: Group 1 post-campaign feature
    - g2_21: Group 2 post-campaign feature
    - c_28: Comparison post-campaign feature
*/

WITH staged AS (
    SELECT *
    FROM {{ ref('stg_raw') }}
),

targets AS (
    SELECT
        -- Primary key
        ID,

        -- Batch identifier
        LOAD_TIMESTAMP,

        -- Target variable
        target,

        -- Post-campaign features (for analysis, not training)
        g1_21,
        g2_21,
        c_28

    FROM staged
)

SELECT * FROM targets
