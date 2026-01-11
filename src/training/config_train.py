"""Configuration for model training using msgspec."""

import msgspec

__all__ = ["CatBoostConfig", "TrainingConfig"]


class CatBoostConfig(msgspec.Struct):
    """CatBoost hyperparameters.

    Mandatory fields are core hyperparameters that must be tuned per dataset.
    Operational fields have sensible defaults.
    """

    # Mandatory - core hyperparameters
    loss_function: str
    eval_metric: str
    early_stopping_rounds: int
    langevin: bool
    # Operational - sensible defaults
    random_seed: int | None = None
    verbose: bool = False
    allow_writing_files: bool = False
    task_type: str = "CPU"
    thread_count: int | None = None

    def to_dict(self) -> dict:
        """Convert to CatBoost parameter dict, excluding None values."""
        params = {
            "loss_function": self.loss_function,
            "eval_metric": self.eval_metric,
            "early_stopping_rounds": self.early_stopping_rounds,
            "langevin": self.langevin,
            "random_seed": self.random_seed,
            "verbose": self.verbose,
            "allow_writing_files": self.allow_writing_files,
            "task_type": self.task_type,
            "thread_count": self.thread_count,
        }
        return {k: v for k, v in params.items() if v is not None}


class TrainingConfig(msgspec.Struct):
    """Configuration for training pipeline.

    Mandatory fields must be specified in config.yaml.
    New fields have sensible defaults for backward compatibility.
    """

    # Mandatory fields
    target_classes: dict[int, str]
    categorical_features: list[str]
    drop_columns: list[str]
    k_folds_cv: int

    # Vertex AI logging configuration (with defaults)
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
            "correct_target": 100,
            "wrong_target": -50,
            "correct_no_target": 0,
            "wrong_no_target": -100,
        }
    )
