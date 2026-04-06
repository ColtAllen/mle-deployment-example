{% macro log_test_failure(test_name, test_type, severity, column_name, failure_reason, batch_timestamp, triggers_retrain) %}
/*
    Macro to log test failures to the test_failures_log table.

    This macro should be called from on-run-end hooks or custom test wrappers
    to record failures for Cloud Scheduler to query.

    Parameters:
    - test_name: Name of the failing test
    - test_type: Category (unique, not_null, accepted_values, drift, range)
    - severity: 'warn' or 'error'
    - column_name: Column that failed (can be NULL)
    - failure_reason: Description of the failure
    - batch_timestamp: LOAD_TIMESTAMP of the affected batch
    - triggers_retrain: TRUE if this failure should trigger retraining

    Usage in on-run-end hook:
    {% if results | selectattr('status', 'eq', 'fail') | list %}
        {% for result in results %}
            {% if result.status == 'fail' %}
                {{ log_test_failure(
                    test_name=result.node.name,
                    test_type='generic',
                    severity='error',
                    column_name=result.node.column_name,
                    failure_reason=result.message,
                    batch_timestamp='CURRENT_TIMESTAMP()',
                    triggers_retrain=false
                ) }}
            {% endif %}
        {% endfor %}
    {% endif %}
*/

{% set insert_sql %}
INSERT INTO {{ target.schema }}.test_failures_log (
    failure_id,
    test_timestamp,
    test_name,
    test_type,
    severity,
    column_name,
    failure_reason,
    batch_timestamp,
    triggers_retrain
)
VALUES (
    GENERATE_UUID(),
    CURRENT_TIMESTAMP(),
    '{{ test_name }}',
    '{{ test_type }}',
    '{{ severity }}',
    {% if column_name %}'{{ column_name }}'{% else %}NULL{% endif %},
    '{{ failure_reason | replace("'", "''") }}',
    {% if batch_timestamp %}TIMESTAMP('{{ batch_timestamp }}'){% else %}CURRENT_TIMESTAMP(){% endif %},
    {{ triggers_retrain }}
)
{% endset %}

{% do run_query(insert_sql) %}

{% endmacro %}


{% macro log_drift_failure(feature_name, drift_type, current_value, baseline_value, threshold, batch_timestamp) %}
/*
    Convenience macro specifically for logging drift test failures.

    Parameters:
    - feature_name: Name of the feature with drift
    - drift_type: 'feature_drift' or 'target_drift'
    - current_value: Current batch statistic
    - baseline_value: Baseline statistic
    - threshold: Threshold that was exceeded
    - batch_timestamp: LOAD_TIMESTAMP of the affected batch
*/

{% set failure_reason = drift_type ~ ' detected for ' ~ feature_name ~ ': current=' ~ current_value ~ ', baseline=' ~ baseline_value ~ ', threshold=' ~ threshold %}

{{ log_test_failure(
    test_name='test_' ~ drift_type ~ '_' ~ feature_name,
    test_type=drift_type,
    severity='warn',
    column_name=feature_name,
    failure_reason=failure_reason,
    batch_timestamp=batch_timestamp,
    triggers_retrain=true
) }}

{% endmacro %}
