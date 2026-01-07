"""Example request endpoints."""

from fastapi import APIRouter

from src.common.constants import PRE_CAMPAIGN_FEATURES
from src.data_sim.generator import DataGenerator, GeneratorConfig

router = APIRouter()


@router.get(
    "/examples",
    summary="Example Requests",
    description="Get example prediction request payloads.",
)
async def get_examples() -> dict:
    """
    Get example prediction request payloads.

    Returns multiple example requests that can be used for testing:
    - minimal: Minimum valid request with all features set to 0
    - typical: Request with typical feature values
    - random: Randomly generated request

    Also includes curl examples for each.
    """
    # Generate typical example
    generator = DataGenerator(GeneratorConfig(n_samples=1, random_seed=42))
    typical_sample = generator.generate()
    typical_features = {
        col: round(float(typical_sample[col].iloc[0]), 4)
        for col in PRE_CAMPAIGN_FEATURES
    }

    # Generate random example
    generator_random = DataGenerator(GeneratorConfig(n_samples=1, random_seed=123))
    random_sample = generator_random.generate()
    random_features = {
        col: round(float(random_sample[col].iloc[0]), 4)
        for col in PRE_CAMPAIGN_FEATURES
    }

    # Minimal example (all zeros)
    minimal_features = {col: 0.0 for col in PRE_CAMPAIGN_FEATURES}

    return {
        "examples": {
            "minimal": {
                "description": "Minimum valid request with all features set to 0",
                "payload": minimal_features,
            },
            "typical": {
                "description": "Request with typical feature values",
                "payload": typical_features,
            },
            "random": {
                "description": "Randomly generated request",
                "payload": random_features,
            },
        },
        "curl_examples": {
            "predict": (
                'curl -X POST "http://localhost:8000/predict" '
                '-H "Content-Type: application/json" '
                '-H "X-API-Key: your-api-key" '
                f"-d '{_format_json_for_curl(typical_features)}'"
            ),
            "predict_demo": 'curl "http://localhost:8000/predict/demo"',
            "health": 'curl "http://localhost:8000/health"',
        },
        "feature_names": PRE_CAMPAIGN_FEATURES,
        "feature_count": len(PRE_CAMPAIGN_FEATURES),
    }


@router.get(
    "/examples/features",
    summary="Feature Schema",
    description="Get detailed feature schema information.",
)
async def get_feature_schema() -> dict:
    """
    Get detailed feature schema.

    Returns information about each feature including:
    - Feature name
    - Feature group (g1, g2, or c)
    - Whether it's categorical
    - Typical value range
    """
    from src.common.constants import CATEGORICAL_FEATURES

    features = []
    for feature in PRE_CAMPAIGN_FEATURES:
        # Determine group
        if feature.startswith("g1_"):
            group = "group_1"
            description = f"Group 1 feature {feature.split('_')[1]}"
        elif feature.startswith("g2_"):
            group = "group_2"
            description = f"Group 2 feature {feature.split('_')[1]}"
        else:
            group = "comparison"
            description = f"Comparison feature {feature.split('_')[1]}"

        is_categorical = feature in CATEGORICAL_FEATURES

        features.append({
            "name": feature,
            "group": group,
            "description": description,
            "categorical": is_categorical,
            "dtype": "int" if is_categorical else "float",
            "typical_range": [0, 1] if is_categorical else [-100, 100],
        })

    return {
        "features": features,
        "total_count": len(features),
        "categorical_features": CATEGORICAL_FEATURES,
        "groups": {
            "group_1": "g1_1 to g1_20 (20 features)",
            "group_2": "g2_1 to g2_20 (20 features)",
            "comparison": "c_1 to c_27 (27 features)",
        },
    }


def _format_json_for_curl(data: dict) -> str:
    """Format dict as JSON string for curl command."""
    import json
    return json.dumps(data)
