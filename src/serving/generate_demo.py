"""Generate demo_features.json from processed data or with placeholder values."""

import json
from pathlib import Path

import pandas as pd

DEMO_FEATURES_PATH = Path(__file__).parent / "demo_features.json"
DATA_PATH = Path(__file__).parent.parent.parent / "data" / "processed" / "pre_campaign_features.csv"


def generate_demo_features(from_data: bool = True, seed: int = 42) -> dict[str, float]:
    """Generate demo features dict.

    Args:
        from_data: If True, sample from processed data. If False, use placeholders.
        seed: Random seed for sampling.

    Returns:
        Dict of feature name to value.
    """
    if from_data and DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        # Drop non-feature columns
        drop_cols = [c for c in ["ID", "LOAD_TIMESTAMP"] if c in df.columns]
        df = df.drop(columns=drop_cols)
        # Sample one row
        row = df.sample(n=1, random_state=seed).iloc[0]
        return {col: float(row[col]) for col in df.columns}

    # Fallback: generate placeholder values
    features = {}
    for i in range(1, 21):
        features[f"g1_{i}"] = 0.0
        features[f"g2_{i}"] = 0.0
    for i in range(1, 28):
        features[f"c_{i}"] = 0.0
    return features


if __name__ == "__main__":
    features = generate_demo_features()
    with DEMO_FEATURES_PATH.open("w") as f:
        json.dump(features, f, indent=2)
    print(f"Generated {DEMO_FEATURES_PATH} with {len(features)} features")
