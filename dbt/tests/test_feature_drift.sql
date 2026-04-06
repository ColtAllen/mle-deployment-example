/*
    Singular test for feature drift detection on top 10 SHAP features.

    Uses z-score approach to detect drift:
    - Calculates mean of current batch
    - Compares against baseline mean and std from dim_feature_metadata
    - Flags drift if |current_mean - baseline_mean| > z_threshold * baseline_std

    This test returns rows for any features that have drifted.
    Test PASSES if no rows returned (no drift detected).
    Test FAILS if any rows returned (drift detected on one or more features).

    Monitored features: c_2, c_4, g1_1, c_26, g2_1, c_22, g2_16, g2_13, c_3, g2_9
*/

{% set monitored_features = var('top_shap_features', ['c_2', 'c_4', 'g1_1', 'c_26', 'g2_1', 'c_22', 'g2_16', 'g2_13', 'c_3', 'g2_9']) %}
{% set z_threshold = var('drift_z_threshold', 3) %}

WITH baseline AS (
    -- Get baseline stats for each feature where RETRAIN_FLAG = TRUE
    SELECT
        feature_name,
        mean_val AS baseline_mean,
        std_val AS baseline_std,
        LOAD_TIMESTAMP AS baseline_timestamp
    FROM {{ ref('dim_feature_metadata') }}
    WHERE RETRAIN_FLAG = TRUE
    QUALIFY ROW_NUMBER() OVER (PARTITION BY feature_name ORDER BY LOAD_TIMESTAMP DESC) = 1
),

source_data AS (
    SELECT *
    FROM {{ ref('mart_features') }}
),

{% for feature in monitored_features %}
{{ feature }}_current AS (
    SELECT
        LOAD_TIMESTAMP,
        '{{ feature }}' AS feature_name,
        AVG({{ feature }}) AS current_mean,
        COUNT(*) AS row_count
    FROM source_data
    GROUP BY LOAD_TIMESTAMP
),
{% endfor %}

-- Union all current batch stats
current_stats AS (
    {% for feature in monitored_features %}
    SELECT * FROM {{ feature }}_current
    {% if not loop.last %}UNION ALL{% endif %}
    {% endfor %}
),

-- Check for drift
drift_results AS (
    SELECT
        c.LOAD_TIMESTAMP,
        c.feature_name,
        c.current_mean,
        b.baseline_mean,
        b.baseline_std,
        ABS(c.current_mean - b.baseline_mean) AS mean_diff,
        {{ z_threshold }} * COALESCE(b.baseline_std, 0) AS threshold,
        CASE
            WHEN b.baseline_std IS NULL OR b.baseline_std = 0 THEN FALSE
            WHEN ABS(c.current_mean - b.baseline_mean) > {{ z_threshold }} * b.baseline_std THEN TRUE
            ELSE FALSE
        END AS drift_detected
    FROM current_stats c
    LEFT JOIN baseline b ON c.feature_name = b.feature_name
)

-- Return only rows where drift was detected (test fails if any rows returned)
SELECT
    feature_name,
    LOAD_TIMESTAMP AS batch_timestamp,
    current_mean,
    baseline_mean,
    baseline_std,
    mean_diff,
    threshold,
    'Feature drift: mean shifted by ' ||
        CAST(ROUND(SAFE_DIVIDE(mean_diff, baseline_std), 2) AS STRING) ||
        ' std devs (threshold: ' || CAST({{ z_threshold }} AS STRING) || ')' AS failure_reason
FROM drift_results
WHERE drift_detected = TRUE
