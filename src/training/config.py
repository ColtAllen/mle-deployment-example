"""Configuration for model training."""

from dataclasses import dataclass, field


@dataclass
class CatBoostConfig:
    """CatBoost hyperparameters.

    Default values derived from model_tuning.ipynb hyperparameter optimization.
    """

    iterations: int = 500
    learning_rate: float = 0.03
    depth: int = 6
    l2_leaf_reg: float = 3.0
    loss_function: str = "MultiClass"
    eval_metric: str = "Accuracy"
    early_stopping_rounds: int = 50
    random_seed: int = 42
    verbose: bool = False
    task_type: str = "CPU"
    thread_count: int = -1  # Use all available threads

    def to_dict(self) -> dict:
        """Convert to CatBoost parameter dict."""
        return {
            "iterations": self.iterations,
            "learning_rate": self.learning_rate,
            "depth": self.depth,
            "l2_leaf_reg": self.l2_leaf_reg,
            "loss_function": self.loss_function,
            "eval_metric": self.eval_metric,
            "early_stopping_rounds": self.early_stopping_rounds,
            "random_seed": self.random_seed,
            "verbose": self.verbose,
            "task_type": self.task_type,
            "thread_count": self.thread_count,
        }


@dataclass
class TrainingConfig:
    """Configuration for training pipeline."""

    # Data splitting
    test_size: float = 0.20
    random_state: int = 38  # From PRD specification

    # Feature configuration
    categorical_features: list[str] = field(
        default_factory=lambda: ["c_5", "c_6", "c_7", "c_8", "c_24"]
    )

    # Model configuration
    catboost: CatBoostConfig = field(default_factory=CatBoostConfig)

    # MLflow configuration (local development)
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment_name: str = "customer_profitability"

    # GCS registry configuration
    model_bucket: str = "customer-profitability-models"
    model_prefix: str = "models"

    # Minimum performance thresholds
    min_accuracy: float = 0.55
    min_profit_lift: float = 5.0

    def __post_init__(self) -> None:
        """Ensure catboost config is properly initialized."""
        if isinstance(self.catboost, dict):
            self.catboost = CatBoostConfig(**self.catboost)
