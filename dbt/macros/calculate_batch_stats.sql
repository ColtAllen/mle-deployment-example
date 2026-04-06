{% macro calculate_batch_stats(model, feature_name) %}
/*
    Macro to calculate statistics for a feature column per LOAD_TIMESTAMP batch.

    Returns: mean, std, min, max, median, count for the specified feature.

    Usage:
    {{ calculate_batch_stats(ref('stg_raw'), 'c_2') }}
*/

SELECT
    LOAD_TIMESTAMP,
    '{{ feature_name }}' AS feature_name,
    AVG({{ feature_name }}) AS mean_val,
    STDDEV_POP({{ feature_name }}) AS std_val,
    MIN({{ feature_name }}) AS min_val,
    MAX({{ feature_name }}) AS max_val,
    APPROX_QUANTILES({{ feature_name }}, 2)[OFFSET(1)] AS median_val,
    COUNT(*) AS count_val
FROM {{ model }}
GROUP BY LOAD_TIMESTAMP

{% endmacro %}


{% macro calculate_all_batch_stats(model, feature_list) %}
/*
    Macro to calculate statistics for multiple features per LOAD_TIMESTAMP batch.

    Returns unified stats table for all specified features.

    Usage:
    {{ calculate_all_batch_stats(ref('stg_raw'), ['c_2', 'c_4', 'g1_1']) }}
*/

{% for feature in feature_list %}
SELECT
    LOAD_TIMESTAMP,
    '{{ feature }}' AS feature_name,
    AVG({{ feature }}) AS mean_val,
    STDDEV_POP({{ feature }}) AS std_val,
    MIN({{ feature }}) AS min_val,
    MAX({{ feature }}) AS max_val,
    APPROX_QUANTILES({{ feature }}, 2)[OFFSET(1)] AS median_val,
    COUNT(*) AS count_val
FROM {{ model }}
GROUP BY LOAD_TIMESTAMP
{% if not loop.last %}
UNION ALL
{% endif %}
{% endfor %}

{% endmacro %}
