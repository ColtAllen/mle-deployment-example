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
