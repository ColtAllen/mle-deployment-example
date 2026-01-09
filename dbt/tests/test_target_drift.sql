/*
    Singular test for target distribution drift using coefficient of unalikeability.

    Coefficient of unalikeability (Gini impurity) = 1 - SUM(p^2)
    - For balanced 3-class distribution (33%, 33%, 33%): ~0.67
    - For skewed distribution (90%, 5%, 5%): ~0.185

    Drift is detected if:
    |current_unalikeability - baseline_unalikeability| > threshold

    This test returns rows if target drift is detected.
    Test PASSES if no rows returned (no drift detected).
    Test FAILS if any rows returned (target drift detected).
*/

{% set drift_threshold = var('unalikeability_threshold', 0.1) %}

WITH baseline AS (
    -- Get baseline unalikeability where RETRAIN_FLAG = TRUE
    SELECT
        unalikeability AS baseline_unalikeability,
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

-- Calculate unalikeability for current batch
current_unalikeability AS (
    SELECT
        LOAD_TIMESTAMP,
        target_0_pct,
        target_1_pct,
        target_2_pct,
        1 - (
            POWER(target_0_pct, 2) +
            POWER(target_1_pct, 2) +
            POWER(target_2_pct, 2)
        ) AS current_unalikeability
    FROM current_distribution
),

-- Check for drift
drift_results AS (
    SELECT
        c.LOAD_TIMESTAMP,
        c.current_unalikeability,
        b.baseline_unalikeability,
        ABS(c.current_unalikeability - b.baseline_unalikeability) AS unalikeability_diff,
        {{ drift_threshold }} AS threshold,
        CASE
            WHEN ABS(c.current_unalikeability - b.baseline_unalikeability) > {{ drift_threshold }} THEN TRUE
            ELSE FALSE
        END AS drift_detected,
        c.target_0_pct AS current_target_0_pct,
        c.target_1_pct AS current_target_1_pct,
        c.target_2_pct AS current_target_2_pct,
        b.baseline_target_0_pct,
        b.baseline_target_1_pct,
        b.baseline_target_2_pct
    FROM current_unalikeability c
    CROSS JOIN baseline b
)

-- Return only rows where drift was detected (test fails if any rows returned)
SELECT
    'target' AS feature_name,
    LOAD_TIMESTAMP AS batch_timestamp,
    current_unalikeability,
    baseline_unalikeability,
    unalikeability_diff,
    threshold,
    'Target drift: unalikeability changed from ' ||
        CAST(ROUND(baseline_unalikeability, 4) AS STRING) ||
        ' to ' ||
        CAST(ROUND(current_unalikeability, 4) AS STRING) ||
        ' (diff: ' ||
        CAST(ROUND(unalikeability_diff, 4) AS STRING) ||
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
