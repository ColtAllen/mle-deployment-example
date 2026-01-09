"""CLI utilities for msgspec-based argument parsing."""

from __future__ import annotations

import argparse
from typing import Union, get_args, get_origin, get_type_hints

import msgspec


def add_struct_to_parser(
    parser: argparse.ArgumentParser,
    struct_type: type[msgspec.Struct],
    prefix: str = "",
) -> None:
    """Add msgspec.Struct fields to ArgumentParser.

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


def merge_cli_overrides(
    config_dict: dict,
    args: argparse.Namespace,
    struct_type: type[msgspec.Struct],
) -> dict:
    """Merge CLI arguments into config dict.

    Only includes arguments that match fields in the struct type
    and have non-None values.

    Args:
        config_dict: Base config loaded from YAML
        args: Parsed CLI arguments
        struct_type: Target struct type for field name matching

    Returns:
        Merged config dict ready for msgspec.convert()
    """
    struct_fields = set(struct_type.__struct_fields__)
    args_dict = vars(args)

    # Only include overrides for fields that exist in the struct
    overrides = {k: v for k, v in args_dict.items() if v is not None and k in struct_fields}

    return {**config_dict, **overrides}
