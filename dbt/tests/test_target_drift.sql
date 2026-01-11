/*
    Singular test for target distribution drift using label_drift coefficient.

    Label drift (Gini impurity) = 1 - SUM(p^2)
    - For balanced 3-class distribution (33%, 33%, 33%): ~0.67
    - For skewed distribution (90%, 5%, 5%): ~0.185

    Drift is detected if:
    |current_label_drift - baseline_label_drift| > threshold

    This test returns rows if target drift is detected.
    Test PASSES if no rows returned (no drift detected).
    Test FAILS if any rows returned (target drift detected).
*/

{% set drift_threshold = var('label_drift_threshold', 0.1) %}

WITH baseline AS (
    -- Get baseline label_drift where RETRAIN_FLAG = TRUE
    SELECT
        label_drift AS baseline_label_drift,
        target_0_pct AS baseline_target_0_pct,
        target_1_pct AS baseline_target_1_pct,
        target_2_pct AS baseline_target_2_pct,
        LOAD_TIMESTAMP AS baseline_timestamp
    FROM {{ ref('dim_feature_metadata') }}
    WHERE RETRAIN_FLAG = TRUE
    ORDER BY LOAD_TIMESTAMP DESC
    LIMIT 1
),

source_data AS (
    SELECT *
    FROM {{ ref('mart_targets') }}
),

-- Calculate current batch target distribution
current_distribution AS (
    SELECT
        LOAD_TIMESTAMP,
        COUNT(*) AS total_count,
        SAFE_DIVIDE(COUNTIF(target = 0), COUNT(*)) AS target_0_pct,
        SAFE_DIVIDE(COUNTIF(target = 1), COUNT(*)) AS target_1_pct,
        SAFE_DIVIDE(COUNTIF(target = 2), COUNT(*)) AS target_2_pct
    FROM source_data
    GROUP BY LOAD_TIMESTAMP
),

-- Calculate label_drift for current batch
current_label_drift AS (
    SELECT
        LOAD_TIMESTAMP,
        target_0_pct,
        target_1_pct,
        target_2_pct,
        1 - (
            POWER(target_0_pct, 2) +
            POWER(target_1_pct, 2) +
            POWER(target_2_pct, 2)
        ) AS current_label_drift
    FROM current_distribution
),

-- Check for drift
drift_results AS (
    SELECT
        c.LOAD_TIMESTAMP,
        c.current_label_drift,
        b.baseline_label_drift,
        ABS(c.current_label_drift - b.baseline_label_drift) AS label_drift_diff,
        {{ drift_threshold }} AS threshold,
        CASE
            WHEN ABS(c.current_label_drift - b.baseline_label_drift) > {{ drift_threshold }} THEN TRUE
            ELSE FALSE
        END AS drift_detected,
        c.target_0_pct AS current_target_0_pct,
        c.target_1_pct AS current_target_1_pct,
        c.target_2_pct AS current_target_2_pct,
        b.baseline_target_0_pct,
        b.baseline_target_1_pct,
        b.baseline_target_2_pct
    FROM current_label_drift c
    CROSS JOIN baseline b
)

-- Return only rows where drift was detected (test fails if any rows returned)
SELECT
    'target' AS feature_name,
    LOAD_TIMESTAMP AS batch_timestamp,
    current_label_drift,
    baseline_label_drift,
    label_drift_diff,
    threshold,
    'Target drift: label_drift changed from ' ||
        CAST(ROUND(baseline_label_drift, 4) AS STRING) ||
        ' to ' ||
        CAST(ROUND(current_label_drift, 4) AS STRING) ||
        ' (diff: ' ||
        CAST(ROUND(label_drift_diff, 4) AS STRING) ||
        ', threshold: ' ||
        CAST({{ drift_threshold }} AS STRING) ||
        ')' AS failure_reason,
    'Current: [' ||
        CAST(ROUND(current_target_0_pct * 100, 1) AS STRING) || '%, ' ||
        CAST(ROUND(current_target_1_pct * 100, 1) AS STRING) || '%, ' ||
        CAST(ROUND(current_target_2_pct * 100, 1) AS STRING) || '%] ' ||
    'Baseline: [' ||
        CAST(ROUND(baseline_target_0_pct * 100, 1) AS STRING) || '%, ' ||
        CAST(ROUND(baseline_target_1_pct * 100, 1) AS STRING) || '%, ' ||
        CAST(ROUND(baseline_target_2_pct * 100, 1) AS STRING) || '%]' AS distribution_detail
FROM drift_results
WHERE drift_detected = TRUE
