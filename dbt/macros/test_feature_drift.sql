{% macro test_feature_drift(model, column_name, z_threshold=None) %}
/*
    Custom test macro for z-score based feature drift detection.

    Compares the mean of the current batch against the baseline mean and std
    from dim_feature_metadata where RETRAIN_FLAG = TRUE.

    Drift is detected if: |current_mean - baseline_mean| > z_threshold * baseline_std

    Parameters:
    - model: The model to test
    - column_name: The feature column to check for drift
    - z_threshold: Number of standard deviations for drift threshold (default: 3)

    Returns rows if drift is detected (test fails if any rows returned).
*/

{% set z_thresh = z_threshold if z_threshold is not none else var('drift_z_threshold', 3) %}

WITH baseline AS (
    SELECT
        mean_val AS baseline_mean,
        std_val AS baseline_std,
        LOAD_TIMESTAMP AS baseline_timestamp
    FROM {{ ref('dim_feature_metadata') }}
    WHERE feature_name = '{{ column_name }}'
      AND RETRAIN_FLAG = TRUE
    ORDER BY LOAD_TIMESTAMP DESC
    LIMIT 1
),

current_batch AS (
    SELECT
        LOAD_TIMESTAMP,
        AVG({{ column_name }}) AS current_mean,
        COUNT(*) AS row_count
    FROM {{ model }}
    GROUP BY LOAD_TIMESTAMP
),

drift_check AS (
    SELECT
        c.LOAD_TIMESTAMP,
        c.current_mean,
        b.baseline_mean,
        b.baseline_std,
        ABS(c.current_mean - b.baseline_mean) AS mean_diff,
        {{ z_thresh }} * COALESCE(b.baseline_std, 0) AS threshold,
        CASE
            WHEN b.baseline_std IS NULL OR b.baseline_std = 0 THEN FALSE
            WHEN ABS(c.current_mean - b.baseline_mean) > {{ z_thresh }} * b.baseline_std THEN TRUE
            ELSE FALSE
        END AS drift_detected
    FROM current_batch c
    CROSS JOIN baseline b
)

SELECT
    '{{ column_name }}' AS feature_name,
    LOAD_TIMESTAMP,
    current_mean,
    baseline_mean,
    baseline_std,
    mean_diff,
    threshold,
    'Feature drift detected: mean shifted by ' ||
        CAST(ROUND(mean_diff / NULLIF(baseline_std, 0), 2) AS STRING) ||
        ' standard deviations' AS failure_reason
FROM drift_check
WHERE drift_detected = TRUE

{% endmacro %}
