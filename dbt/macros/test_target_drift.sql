{% macro test_target_drift(model, threshold=None) %}
/*
    Custom test macro for target distribution drift using coefficient of unalikeability.

    Compares the unalikeability coefficient of the current batch against the baseline
    from dim_feature_metadata where RETRAIN_FLAG = TRUE.

    Unalikeability (Gini impurity) = 1 - SUM(p^2) where p is proportion of each class.
    - For balanced 3-class: 1 - 3*(1/3)^2 = 0.67
    - For skewed (90%, 5%, 5%): 1 - (0.81 + 0.0025 + 0.0025) = 0.185

    Drift is detected if: |current_unalikeability - baseline_unalikeability| > threshold

    Parameters:
    - model: The model to test (should have 'target' column)
    - threshold: Difference threshold for drift detection (default: 0.1)

    Returns rows if drift is detected (test fails if any rows returned).
*/

{% set drift_threshold = threshold if threshold is not none else var('unalikeability_threshold', 0.1) %}

WITH baseline AS (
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

current_batch AS (
    SELECT
        LOAD_TIMESTAMP,
        COUNT(*) AS total_count,
        SAFE_DIVIDE(COUNTIF(target = 0), COUNT(*)) AS target_0_pct,
        SAFE_DIVIDE(COUNTIF(target = 1), COUNT(*)) AS target_1_pct,
        SAFE_DIVIDE(COUNTIF(target = 2), COUNT(*)) AS target_2_pct
    FROM {{ model }}
    GROUP BY LOAD_TIMESTAMP
),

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
    FROM current_batch
),

drift_check AS (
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

SELECT
    'target' AS feature_name,
    LOAD_TIMESTAMP,
    current_unalikeability,
    baseline_unalikeability,
    unalikeability_diff,
    threshold,
    'Target distribution drift detected: unalikeability changed from ' ||
        CAST(ROUND(baseline_unalikeability, 4) AS STRING) ||
        ' to ' ||
        CAST(ROUND(current_unalikeability, 4) AS STRING) ||
        ' (diff: ' ||
        CAST(ROUND(unalikeability_diff, 4) AS STRING) ||
        ')' AS failure_reason,
    current_target_0_pct,
    current_target_1_pct,
    current_target_2_pct,
    baseline_target_0_pct,
    baseline_target_1_pct,
    baseline_target_2_pct
FROM drift_check
WHERE drift_detected = TRUE

{% endmacro %}
