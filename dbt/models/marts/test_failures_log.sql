{{
    config(
        materialized='incremental',
        schema='marts',
        unique_key='failure_id',
        on_schema_change='append_new_columns'
    )
}}

/*
    Test failures log for Cloud Scheduler integration.

    This table stores test failures from dbt tests and custom drift detection.
    Cloud Scheduler can query this table to determine if retraining should be triggered.

    Columns:
    - failure_id: Unique identifier for each failure (generated)
    - test_timestamp: When the test was run
    - test_name: Name of the failing test
    - test_type: Category of test (unique, not_null, accepted_values, drift, range)
    - severity: warn or error
    - column_name: Column that failed the test (if applicable)
    - failure_reason: Description of why the test failed
    - batch_timestamp: LOAD_TIMESTAMP of the batch that triggered the failure
    - triggers_retrain: Whether this failure should trigger model retraining

    Usage:
    - Query for triggers_retrain = TRUE to determine if retraining is needed
    - This table is populated by the log_test_failure macro

    Note: This model creates an empty structure. Rows are inserted via the
    log_test_failure macro called from test hooks.
*/

-- Create empty structure for the incremental table
-- Actual data is inserted by the log_test_failure macro

{% if is_incremental() %}

-- For incremental runs, select nothing (data comes from macro inserts)
SELECT
    CAST(NULL AS STRING) AS failure_id,
    CAST(NULL AS TIMESTAMP) AS test_timestamp,
    CAST(NULL AS STRING) AS test_name,
    CAST(NULL AS STRING) AS test_type,
    CAST(NULL AS STRING) AS severity,
    CAST(NULL AS STRING) AS column_name,
    CAST(NULL AS STRING) AS failure_reason,
    CAST(NULL AS TIMESTAMP) AS batch_timestamp,
    CAST(NULL AS BOOL) AS triggers_retrain
WHERE FALSE

{% else %}

-- For full refresh, create the table structure
SELECT
    CAST(NULL AS STRING) AS failure_id,
    CAST(NULL AS TIMESTAMP) AS test_timestamp,
    CAST(NULL AS STRING) AS test_name,
    CAST(NULL AS STRING) AS test_type,
    CAST(NULL AS STRING) AS severity,
    CAST(NULL AS STRING) AS column_name,
    CAST(NULL AS STRING) AS failure_reason,
    CAST(NULL AS TIMESTAMP) AS batch_timestamp,
    CAST(NULL AS BOOL) AS triggers_retrain
WHERE FALSE

{% endif %}
