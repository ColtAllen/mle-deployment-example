"""Constants for the ML pipeline.

Feature lists, categorical features, and business metrics extracted from
the exploratory notebooks (eda.ipynb, model_tuning.ipynb).
"""

from typing import Final

# Feature column names
# Group 1 pre-campaign features (20 features)
G1_FEATURES: Final[list[str]] = [f"g1_{i}" for i in range(1, 21)]

# Group 2 pre-campaign features (20 features)
G2_FEATURES: Final[list[str]] = [f"g2_{i}" for i in range(1, 21)]

# Comparison pre-campaign features (27 features)
C_FEATURES: Final[list[str]] = [f"c_{i}" for i in range(1, 28)]

# All pre-campaign features used for prediction (67 total)
PRE_CAMPAIGN_FEATURES: Final[list[str]] = G1_FEATURES + G2_FEATURES + C_FEATURES

# Post-campaign features (not used for prediction, used for training targets)
POST_CAMPAIGN_FEATURES: Final[list[str]] = ["g1_21", "g2_21", "c_28"]

# All features (pre + post campaign)
ALL_FEATURES: Final[list[str]] = PRE_CAMPAIGN_FEATURES + POST_CAMPAIGN_FEATURES

# Categorical features identified in EDA
# These have low cardinality (2-5 unique values)
CATEGORICAL_FEATURES: Final[list[str]] = ["c_5", "c_6", "c_7", "c_8", "c_24"]

# Target class definitions
TARGET_CLASSES: Final[dict[int, str]] = {
    0: "neither",  # Neither group is profitable
    1: "group_1",  # Group 1 is most profitable
    2: "group_2",  # Group 2 is most profitable
}

# Target class distribution (from EDA)
TARGET_DISTRIBUTION: Final[dict[int, float]] = {
    0: 0.252,  # 25.2% neither profitable
    1: 0.465,  # 46.5% group 1 profitable
    2: 0.283,  # 28.3% group 2 profitable
}

# Business profit payoffs (from PRD)
PROFIT_PAYOFFS: Final[dict[str, int]] = {
    "correct_target": 100,       # Correctly identify profitable group
    "wrong_target": -50,         # Target wrong group (some value captured)
    "neither_targeted": -100,    # Target when neither is profitable
    "neither_skipped": 0,        # Correctly skip when neither profitable
}

# Model training configuration (from model_tuning.ipynb)
CATBOOST_DEFAULT_PARAMS: Final[dict] = {
    "iterations": 500,
    "loss_function": "MultiClass",
    "eval_metric": "Accuracy",
    "early_stopping_rounds": 50,
    "random_seed": 42,
    "verbose": False,
}

# Train/test split configuration
TRAIN_TEST_SPLIT_PARAMS: Final[dict] = {
    "test_size": 0.2,
    "random_state": 38,
}

# Model performance thresholds (from PRD)
PERFORMANCE_THRESHOLDS: Final[dict[str, float]] = {
    "min_accuracy": 0.58,
    "min_profit_lift": 6.0,  # 600%
    "min_targeting_accuracy": 0.75,
}

# Model comparison thresholds (for retraining decisions)
MODEL_COMPARISON_THRESHOLDS: Final[dict[str, float]] = {
    "accuracy_degradation": 0.02,      # Alert if accuracy drops by 2%
    "profit_lift_degradation": 0.05,   # Alert if profit lift drops by 5%
    "targeting_accuracy_degradation": 0.03,  # Alert if targeting accuracy drops by 3%
}

# Data simulation parameters
DATA_SIMULATION_PARAMS: Final[dict] = {
    "daily_batch_size_min": 50,
    "daily_batch_size_max": 100,
    "spurious_data_rate": 0.30,  # 30% chance of spurious data per record
}

# Primary key column name
PRIMARY_KEY: Final[str] = "comparison_id"
