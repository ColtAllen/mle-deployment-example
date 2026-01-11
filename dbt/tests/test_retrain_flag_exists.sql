/*
    Singular test to verify at least one batch has RETRAIN_FLAG = TRUE.

    This ensures the baseline for drift comparison exists.
    Test PASSES if at least one row has RETRAIN_FLAG = TRUE.
    Test FAILS if no rows have RETRAIN_FLAG = TRUE (no baseline).
*/

SELECT 1 AS validation_check
FROM {{ ref('dim_feature_metadata') }}
WHERE RETRAIN_FLAG = TRUE
HAVING COUNT(*) = 0
-- Returns 0 rows if at least one RETRAIN_FLAG = TRUE (test passes)
-- Returns 1 row if no RETRAIN_FLAG = TRUE (test fails)
