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
            "langevin": self.langevin,
            "verbose": self.verbose,
            "task_type": self.task_type,
            "thread_count": self.thread_count,
            "allow_writing_files": self.allow_writing_files,
        }


class TrainingConfig(msgspec.Struct):
    """Configuration for training pipeline.

    Mandatory fields must be specified in config.yaml.
    New fields have sensible defaults for backward compatibility.
    """

    # Mandatory fields
    test_size: float
    random_state: int
    target_classes: dict[int, str]
    categorical_features: list[str]
    drop_columns: list[str]
    k_folds_cv: int
    min_accuracy: float
    min_profit_lift: float

    # Vertex AI logging configuration (with defaults)
    generate_shap_plot: bool = True
    shap_n_bars: int = 10
    classification_avg: str = "weighted avg"
    confusion_normalize: str = "all"
    exclude_params: list[str] = msgspec.field(
        default_factory=lambda: [
            "combinations_ctr",
            "simple_ctr",
            "pool_metainfo_options",
            "class_names",
        ]
    )
    metric_payoff: dict[str, int] = msgspec.field(
        default_factory=lambda: {
            "correct_target": 50,
            "wrong_target": -50,
            "correct_no_target": 0,
            "wrong_no_target": -100,
        }
    )
