{% macro test_value_in_range(model, column_name) %}
/*
    Custom test macro for dynamic min/max validation.

    Compares column values against baseline min/max from dim_feature_metadata
    where RETRAIN_FLAG = TRUE.

    Returns rows that fall outside the baseline range.
    Any returned rows indicate a test failure.
*/

{% set baseline_query %}
    SELECT
        min_val,
        max_val
    FROM {{ ref('dim_feature_metadata') }}
    WHERE feature_name = '{{ column_name }}'
      AND RETRAIN_FLAG = TRUE
    ORDER BY LOAD_TIMESTAMP DESC
    LIMIT 1
{% endset %}

WITH baseline AS (
    {{ baseline_query }}
),

validation AS (
    SELECT
        t.{{ column_name }},
        t.ID,
        b.min_val,
        b.max_val
    FROM {{ model }} t
    CROSS JOIN baseline b
    WHERE t.{{ column_name }} < b.min_val
       OR t.{{ column_name }} > b.max_val
)

SELECT *
FROM validation

{% endmacro %}
