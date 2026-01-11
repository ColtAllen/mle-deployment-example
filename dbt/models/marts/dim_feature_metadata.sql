{{
    config(
        materialized='table'
    )
}}

/*
    Feature metadata table for drift detection.

    Calculates per-batch statistics for:
    - Top 10 SHAP features: c_2, c_4, g1_1, c_26, g2_1, c_22, g2_16, g2_13, c_3, g2_9
    - Target distribution and label_drift coefficient (Gini impurity)

    RETRAIN_FLAG logic - set to TRUE when ANY condition is met:
    - First batch (baseline for comparison)
    - Feature Z-score drift exceeds threshold (drift_z_threshold)
    - Feature values out of baseline min/max range
    - Label drift exceeds threshold (label_drift_threshold)
*/

{% set monitored_features = var('top_shap_features', ['c_2', 'c_4', 'g1_1', 'c_26', 'g2_1', 'c_22', 'g2_16', 'g2_13', 'c_3', 'g2_9']) %}

WITH source AS (
    SELECT *
    FROM {{ ref('stg_raw') }}
),

-- Get the first batch timestamp (baseline)
first_batch AS (
    SELECT MIN(LOAD_TIMESTAMP) AS baseline_timestamp
    FROM source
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

-- Baseline feature stats (first batch)
baseline_feature_stats AS (
    SELECT
        feature_name,
        mean_val AS baseline_mean,
        std_val AS baseline_std,
        min_val AS baseline_min,
        max_val AS baseline_max
    FROM feature_stats fs
    CROSS JOIN first_batch fb
    WHERE fs.LOAD_TIMESTAMP = fb.baseline_timestamp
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

-- Calculate label_drift (Gini impurity) for target distribution
-- Formula: 1 - SUM(p^2) where p is proportion of each class
-- 0.0 = all one class (max imbalance), 0.667 = perfectly balanced
target_label_drift AS (
    SELECT
        LOAD_TIMESTAMP,
        1 - (
            POWER(target_0_pct, 2) +
            POWER(target_1_pct, 2) +
            POWER(target_2_pct, 2)
        ) AS label_drift
    FROM target_distribution
),

-- Baseline label_drift (first batch)
baseline_label_drift AS (
    SELECT label_drift AS baseline_label_drift
    FROM target_label_drift tld
    CROSS JOIN first_batch fb
    WHERE tld.LOAD_TIMESTAMP = fb.baseline_timestamp
),

-- Calculate drift metrics per batch per feature
drift_metrics AS (
    SELECT
        fs.LOAD_TIMESTAMP,
        fs.feature_name,
        -- Z-score drift: how many std devs from baseline mean
        SAFE_DIVIDE(
            ABS(fs.mean_val - bfs.baseline_mean),
            NULLIF(bfs.baseline_std, 0)
        ) AS z_score_drift,
        -- Out-of-range detection: current min/max outside baseline range
        CASE
            WHEN fs.min_val < bfs.baseline_min OR fs.max_val > bfs.baseline_max
            THEN TRUE
            ELSE FALSE
        END AS out_of_range
    FROM feature_stats fs
    JOIN baseline_feature_stats bfs ON fs.feature_name = bfs.feature_name
    CROSS JOIN first_batch fb
    WHERE fs.LOAD_TIMESTAMP != fb.baseline_timestamp
),

-- Calculate label drift score per batch
label_drift_scores AS (
    SELECT
        tld.LOAD_TIMESTAMP,
        ABS(tld.label_drift - bld.baseline_label_drift) AS label_drift_score
    FROM target_label_drift tld
    CROSS JOIN baseline_label_drift bld
    CROSS JOIN first_batch fb
    WHERE tld.LOAD_TIMESTAMP != fb.baseline_timestamp
),

-- Aggregate drift flags per batch
batch_drift_flags AS (
    SELECT
        dm.LOAD_TIMESTAMP,
        MAX(CASE WHEN dm.z_score_drift > {{ var('drift_z_threshold', 2) }} THEN 1 ELSE 0 END) AS feature_drift_detected,
        MAX(CASE WHEN dm.out_of_range THEN 1 ELSE 0 END) AS range_drift_detected,
        MAX(CASE WHEN lds.label_drift_score > {{ var('label_drift_threshold', 0.1) }} THEN 1 ELSE 0 END) AS label_drift_detected
    FROM drift_metrics dm
    LEFT JOIN label_drift_scores lds ON dm.LOAD_TIMESTAMP = lds.LOAD_TIMESTAMP
    GROUP BY dm.LOAD_TIMESTAMP
),

-- Combine feature stats with target stats and drift flags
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
        tld.label_drift,
        -- RETRAIN_FLAG: TRUE when first batch OR any drift detected
        CASE
            WHEN fs.LOAD_TIMESTAMP = fb.baseline_timestamp THEN TRUE
            WHEN COALESCE(bdf.feature_drift_detected, 0) = 1 THEN TRUE
            WHEN COALESCE(bdf.range_drift_detected, 0) = 1 THEN TRUE
            WHEN COALESCE(bdf.label_drift_detected, 0) = 1 THEN TRUE
            ELSE FALSE
        END AS RETRAIN_FLAG,
        -- Expose drift reasons for debugging
        COALESCE(bdf.feature_drift_detected, 0) AS feature_drift_detected,
        COALESCE(bdf.range_drift_detected, 0) AS range_drift_detected,
        COALESCE(bdf.label_drift_detected, 0) AS label_drift_detected
    FROM feature_stats fs
    LEFT JOIN target_distribution td ON fs.LOAD_TIMESTAMP = td.LOAD_TIMESTAMP
    LEFT JOIN target_label_drift tld ON fs.LOAD_TIMESTAMP = tld.LOAD_TIMESTAMP
    LEFT JOIN batch_drift_flags bdf ON fs.LOAD_TIMESTAMP = bdf.LOAD_TIMESTAMP
    CROSS JOIN first_batch fb
)

SELECT * FROM final
