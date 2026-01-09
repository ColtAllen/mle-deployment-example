{{
    config(
        materialized='table',
        schema='marts'
    )
}}

/*
    Feature metadata table for drift detection.

    Calculates per-batch statistics for:
    - Top 10 SHAP features: c_2, c_4, g1_1, c_26, g2_1, c_22, g2_16, g2_13, c_3, g2_9
    - Target distribution and unalikeability coefficient

    RETRAIN_FLAG is set to FALSE by default.
    After a model retrain, update the most recent batch to RETRAIN_FLAG = TRUE
    to establish it as the new baseline for drift comparison.
*/

{% set monitored_features = var('top_shap_features', ['c_2', 'c_4', 'g1_1', 'c_26', 'g2_1', 'c_22', 'g2_16', 'g2_13', 'c_3', 'g2_9']) %}

WITH source AS (
    SELECT *
    FROM {{ ref('stg_raw') }}
),

-- Calculate feature statistics per batch
{% for feature in monitored_features %}
{{ feature }}_stats AS (
    SELECT
        LOAD_TIMESTAMP,
        '{{ feature }}' AS feature_name,
        AVG({{ feature }}) AS mean_val,
        STDDEV_POP({{ feature }}) AS std_val,
        MIN({{ feature }}) AS min_val,
        MAX({{ feature }}) AS max_val,
        APPROX_QUANTILES({{ feature }}, 2)[OFFSET(1)] AS median_val,
        COUNT(*) AS count_val
    FROM source
    GROUP BY LOAD_TIMESTAMP
),
{% endfor %}

-- Union all feature stats
feature_stats AS (
    {% for feature in monitored_features %}
    SELECT * FROM {{ feature }}_stats
    {% if not loop.last %}UNION ALL{% endif %}
    {% endfor %}
),

-- Calculate target distribution per batch
target_distribution AS (
    SELECT
        LOAD_TIMESTAMP,
        COUNT(*) AS total_count,
        COUNTIF(target = 0) AS target_0_count,
        COUNTIF(target = 1) AS target_1_count,
        COUNTIF(target = 2) AS target_2_count,
        SAFE_DIVIDE(COUNTIF(target = 0), COUNT(*)) AS target_0_pct,
        SAFE_DIVIDE(COUNTIF(target = 1), COUNT(*)) AS target_1_pct,
        SAFE_DIVIDE(COUNTIF(target = 2), COUNT(*)) AS target_2_pct
    FROM source
    GROUP BY LOAD_TIMESTAMP
),

-- Calculate coefficient of unalikeability (Gini impurity) for target
-- Formula: 1 - SUM(p^2) where p is proportion of each class
target_unalikeability AS (
    SELECT
        LOAD_TIMESTAMP,
        1 - (
            POWER(target_0_pct, 2) +
            POWER(target_1_pct, 2) +
            POWER(target_2_pct, 2)
        ) AS unalikeability
    FROM target_distribution
),

-- Combine feature stats with target stats
final AS (
    SELECT
        fs.LOAD_TIMESTAMP,
        fs.feature_name,
        fs.mean_val,
        fs.std_val,
        fs.min_val,
        fs.max_val,
        fs.median_val,
        fs.count_val,
        td.target_0_pct,
        td.target_1_pct,
        td.target_2_pct,
        tu.unalikeability,
        FALSE AS RETRAIN_FLAG  -- Default to FALSE; set TRUE on baseline after retrain
    FROM feature_stats fs
    LEFT JOIN target_distribution td ON fs.LOAD_TIMESTAMP = td.LOAD_TIMESTAMP
    LEFT JOIN target_unalikeability tu ON fs.LOAD_TIMESTAMP = tu.LOAD_TIMESTAMP
)

SELECT * FROM final
