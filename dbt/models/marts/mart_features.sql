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
    2. Imputes NULL values with baseline medians for monitored features
    3. Flags imputed rows with row_modified = TRUE
    4. Provides clean feature set for ML training

    Features:
    - g1_1 to g1_20: Group 1 pre-campaign features (20)
    - g2_1 to g2_20: Group 2 pre-campaign features (20)
    - c_1 to c_27: Comparison pre-campaign features (27)

    Categorical features: c_5, c_6, c_7, c_8, c_24

    Training SQL should filter: WHERE row_modified IS NULL
*/

{% set monitored_features = var('top_shap_features', ['c_2', 'c_4', 'g1_1', 'c_26', 'g2_1', 'c_22', 'g2_16', 'g2_13', 'c_3', 'g2_9']) %}

WITH staged AS (
    SELECT *
    FROM {{ ref('stg_raw') }}
),

-- Get baseline medians from most recent RETRAIN_FLAG = TRUE batch
-- If no baseline exists yet, use overall medians from most recent batch
baseline_medians AS (
    SELECT
        feature_name,
        median_val
    FROM {{ ref('dim_feature_metadata') }}
    WHERE RETRAIN_FLAG = TRUE
    QUALIFY ROW_NUMBER() OVER (PARTITION BY feature_name ORDER BY LOAD_TIMESTAMP DESC) = 1
),

-- Fallback: if no baseline exists, use most recent batch
fallback_medians AS (
    SELECT
        feature_name,
        median_val
    FROM {{ ref('dim_feature_metadata') }}
    QUALIFY ROW_NUMBER() OVER (PARTITION BY feature_name ORDER BY LOAD_TIMESTAMP DESC) = 1
),

-- Pivot medians for easy access
medians AS (
    SELECT
        feature_name,
        COALESCE(b.median_val, f.median_val) AS median_val
    FROM fallback_medians f
    LEFT JOIN baseline_medians b USING (feature_name)
),

-- Pivot to get individual feature medians
median_values AS (
    SELECT
        {% for feature in monitored_features %}
        MAX(CASE WHEN feature_name = '{{ feature }}' THEN median_val END) AS {{ feature }}_median{% if not loop.last %},{% endif %}
        {% endfor %}
    FROM medians
),

-- Apply imputation and flag rows
features AS (
    SELECT
        -- Primary key
        s.ID,

        -- Batch identifier
        s.LOAD_TIMESTAMP,

        -- Group 1 pre-campaign features (20)
        {% if 'g1_1' in monitored_features %}COALESCE(s.g1_1, m.g1_1_median){% else %}s.g1_1{% endif %} AS g1_1,
        s.g1_2,
        s.g1_3,
        s.g1_4,
        s.g1_5,
        s.g1_6,
        s.g1_7,
        s.g1_8,
        s.g1_9,
        s.g1_10,
        s.g1_11,
        s.g1_12,
        s.g1_13,
        s.g1_14,
        s.g1_15,
        s.g1_16,
        s.g1_17,
        s.g1_18,
        s.g1_19,
        s.g1_20,

        -- Group 2 pre-campaign features (20)
        {% if 'g2_1' in monitored_features %}COALESCE(s.g2_1, m.g2_1_median){% else %}s.g2_1{% endif %} AS g2_1,
        s.g2_2,
        {% if 'g2_3' in monitored_features %}COALESCE(s.g2_3, m.g2_3_median){% else %}s.g2_3{% endif %} AS g2_3,
        s.g2_4,
        s.g2_5,
        s.g2_6,
        s.g2_7,
        s.g2_8,
        {% if 'g2_9' in monitored_features %}COALESCE(s.g2_9, m.g2_9_median){% else %}s.g2_9{% endif %} AS g2_9,
        s.g2_10,
        s.g2_11,
        s.g2_12,
        {% if 'g2_13' in monitored_features %}COALESCE(s.g2_13, m.g2_13_median){% else %}s.g2_13{% endif %} AS g2_13,
        s.g2_14,
        s.g2_15,
        {% if 'g2_16' in monitored_features %}COALESCE(s.g2_16, m.g2_16_median){% else %}s.g2_16{% endif %} AS g2_16,
        s.g2_17,
        s.g2_18,
        s.g2_19,
        s.g2_20,

        -- Comparison pre-campaign features (27)
        s.c_1,
        {% if 'c_2' in monitored_features %}COALESCE(s.c_2, m.c_2_median){% else %}s.c_2{% endif %} AS c_2,
        {% if 'c_3' in monitored_features %}COALESCE(s.c_3, m.c_3_median){% else %}s.c_3{% endif %} AS c_3,
        {% if 'c_4' in monitored_features %}COALESCE(s.c_4, m.c_4_median){% else %}s.c_4{% endif %} AS c_4,
        s.c_5,   -- Categorical
        s.c_6,   -- Categorical
        s.c_7,   -- Categorical
        s.c_8,   -- Categorical
        s.c_9,
        s.c_10,
        s.c_11,
        s.c_12,
        s.c_13,
        s.c_14,
        s.c_15,
        s.c_16,
        s.c_17,
        s.c_18,
        s.c_19,
        s.c_20,
        s.c_21,
        {% if 'c_22' in monitored_features %}COALESCE(s.c_22, m.c_22_median){% else %}s.c_22{% endif %} AS c_22,
        s.c_23,
        s.c_24,  -- Categorical
        s.c_25,
        {% if 'c_26' in monitored_features %}COALESCE(s.c_26, m.c_26_median){% else %}s.c_26{% endif %} AS c_26,
        s.c_27,

        -- Row modification tracking
        CASE
            WHEN (
                {% for feature in monitored_features %}
                s.{{ feature }} IS NULL{% if not loop.last %} OR {% endif %}
                {% endfor %}
            ) THEN TRUE
            ELSE NULL
        END AS row_modified,

        CASE
            WHEN (
                {% for feature in monitored_features %}
                s.{{ feature }} IS NULL{% if not loop.last %} OR {% endif %}
                {% endfor %}
            ) THEN 'imputed'
            ELSE NULL
        END AS modification_type

    FROM staged s
    CROSS JOIN median_values m
)

SELECT * FROM features
