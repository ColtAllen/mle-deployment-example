"""CLI utilities for msgspec-based argument parsing."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Union, get_args, get_origin, get_type_hints

import msgspec
from msgspec.structs import replace as struct_replace

if TYPE_CHECKING:
    from src.common.config import Settings

__all__ = ["add_struct_to_parser", "apply_settings_overrides", "parse_args"]


def add_struct_to_parser(
    parser: argparse.ArgumentParser,
    struct_type: type[msgspec.Struct],
    prefix: str = "",
) -> None:
    """Add msgspec.Struct fields to ArgumentParser for type validation and coercion.

    Args:
        parser: ArgumentParser to add arguments to
        struct_type: msgspec.Struct class to extract fields from
        prefix: Optional prefix for argument names (e.g., "training-")
    """
    hints = get_type_hints(struct_type)
    struct_fields = struct_type.__struct_fields__

    for field_name in struct_fields:
        field_type = hints.get(field_name, str)
        arg_name = f"--{prefix}{field_name.replace('_', '-')}"

        # Handle Optional types (Union with None)
        origin = get_origin(field_type)
        if origin is Union:
            type_args = [a for a in get_args(field_type) if a is not type(None)]
            field_type = type_args[0] if type_args else str

        # Handle list types - keep as string, msgspec.convert handles coercion
        if get_origin(field_type) is list:
            field_type = str

        # Handle bool with BooleanOptionalAction
        if field_type is bool:
            parser.add_argument(
                arg_name,
                action=argparse.BooleanOptionalAction,
                default=None,
            )
        else:
            parser.add_argument(
                arg_name,
                type=str,  # Keep as string, msgspec.convert coerces
                default=None,
            )


def parse_args(
    description: str = "Code Challenge",
    struct_types: list[type[msgspec.Struct]] | None = None,
    extra_args: list[tuple[str, dict]] | None = None,
) -> argparse.Namespace:
    """Parse CLI arguments with optional struct fields and extra args.

    Args:
        description: Parser description
        struct_types: List of msgspec.Struct types to add as CLI overrides
        extra_args: List of (arg_name, kwargs) tuples for additional arguments

    Returns:
        Parsed args namespace
    """
    # Create CLI arg parser and add initial arg for config.yaml
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml file",
    )

    # Add struct fields as CLI overrides
    for struct_type in struct_types or []:
        add_struct_to_parser(parser, struct_type)

    # Add extra arguments
    for arg_name, kwargs in extra_args or []:
        parser.add_argument(arg_name, **kwargs)

    return parser.parse_args()


def apply_settings_overrides(
    settings: Settings,
    args: argparse.Namespace,
) -> Settings:
    """Apply CLI argument overrides to Settings.

    Uses msgspec.structs.replace() to create new Settings with overridden values.
    Only applies non-None CLI args that match Settings fields.

    Args:
        settings: Base Settings from load_config()
        args: Parsed CLI arguments

    Returns:
        New Settings instance with overrides applied
    """
    from src.data_etl.config_etl import DataETLConfig
    from src.training.config_train import TrainingConfig

    args_dict = vars(args)

    # GCP overrides
    gcp_overrides = {}
    if args_dict.get("project_id"):
        gcp_overrides["project_id"] = args_dict["project_id"]
    if args_dict.get("dataset_id"):
        gcp_overrides["dataset_id"] = args_dict["dataset_id"]

    if gcp_overrides:
        settings = struct_replace(settings, gcp=struct_replace(settings.gcp, **gcp_overrides))

    # Data ETL overrides
    etl_overrides = {
        k: v for k, v in args_dict.items() if v is not None and k in DataETLConfig.__struct_fields__
    }
    if etl_overrides:
        settings = struct_replace(
            settings, data_etl=struct_replace(settings.data_etl, **etl_overrides)
        )

    # Training overrides
    training_overrides = {
        k: v
        for k, v in args_dict.items()
        if v is not None and k in TrainingConfig.__struct_fields__
    }
    if training_overrides:
        settings = struct_replace(
            settings, training=struct_replace(settings.training, **training_overrides)
        )

    return settings
