{% macro impute_median(column_name, model_ref) %}
/*
    Macro to impute NULL values with the baseline median from dim_feature_metadata.

    Gets the median value from the most recent baseline (RETRAIN_FLAG = TRUE)
    in dim_feature_metadata and uses COALESCE to replace NULLs.

    Parameters:
    - column_name: The column to impute
    - model_ref: Reference to the model being queried (for aliasing)

    Usage in a model:
    SELECT
        {{ impute_median('c_2', 's') }} AS c_2
    FROM {{ ref('stg_raw') }} s

    Returns: COALESCE expression that falls back to baseline median
*/

COALESCE(
    {{ model_ref }}.{{ column_name }},
    (
        SELECT median_val
        FROM {{ ref('dim_feature_metadata') }}
        WHERE feature_name = '{{ column_name }}'
          AND RETRAIN_FLAG = TRUE
        ORDER BY LOAD_TIMESTAMP DESC
        LIMIT 1
    )
)

{% endmacro %}


{% macro get_baseline_median(column_name) %}
/*
    Macro to get the baseline median for a feature.

    Returns a scalar subquery that gets the median from the most recent
    baseline in dim_feature_metadata.

    Parameters:
    - column_name: The feature column name

    Usage:
    SELECT {{ get_baseline_median('c_2') }} AS c_2_baseline_median
*/

(
    SELECT median_val
    FROM {{ ref('dim_feature_metadata') }}
    WHERE feature_name = '{{ column_name }}'
      AND RETRAIN_FLAG = TRUE
    ORDER BY LOAD_TIMESTAMP DESC
    LIMIT 1
)

{% endmacro %}


{% macro get_baseline_stats(column_name) %}
/*
    Macro to get all baseline statistics for a feature.

    Returns a CTE-friendly subquery with all stats from the most recent baseline.

    Parameters:
    - column_name: The feature column name

    Usage in WITH clause:
    WITH baseline AS (
        {{ get_baseline_stats('c_2') }}
    )
*/

SELECT
    feature_name,
    mean_val,
    std_val,
    min_val,
    max_val,
    median_val,
    count_val,
    LOAD_TIMESTAMP AS baseline_timestamp
FROM {{ ref('dim_feature_metadata') }}
WHERE feature_name = '{{ column_name }}'
  AND RETRAIN_FLAG = TRUE
ORDER BY LOAD_TIMESTAMP DESC
LIMIT 1

{% endmacro %}
