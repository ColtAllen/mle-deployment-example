"""Configuration for model training using msgspec."""

import msgspec


class CatBoostConfig(msgspec.Struct):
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
    thread_count: int = -1
    langevin: bool = True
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
    """Configuration for training pipeline."""

    test_size: float = 0.20
    random_state: int = 38
    categorical_features: list[str] = msgspec.field(
        default_factory=lambda: ["c_5", "c_6", "c_7", "c_8", "c_24"]
    )
    drop_columns: list[str] = msgspec.field(default_factory=lambda: ["ID", "LOAD_TIMESTAMP"])
    k_folds_cv: int = 5
    min_accuracy: float = 0.55
    min_profit_lift: float = 5.0
