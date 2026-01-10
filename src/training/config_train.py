"""Configuration for model training using msgspec."""

import msgspec

__all__ = ["CatBoostConfig", "TrainingConfig"]


class CatBoostConfig(msgspec.Struct):
    """CatBoost hyperparameters.

    Mandatory fields are core hyperparameters that must be tuned per dataset.
    Operational fields have sensible defaults.
    """

    # Mandatory - core hyperparameters
    iterations: int
    learning_rate: float
    depth: int
    l2_leaf_reg: float
    loss_function: str
    eval_metric: str
    early_stopping_rounds: int
    random_seed: int
    langevin: bool
    # Operational - sensible defaults
    verbose: bool = False
    task_type: str = "CPU"
    thread_count: int = -1
    allow_writing_files: bool = False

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
            "allow_writing_files": self.allow_writing_files,
        }


class TrainingConfig(msgspec.Struct):
    """Configuration for training pipeline.

    All fields are mandatory - must be specified in config.yaml.
    """

    test_size: float
    random_state: int
    target_classes: dict[int, str]
    categorical_features: list[str]
    drop_columns: list[str]
    k_folds_cv: int
    min_accuracy: float
    min_profit_lift: float
