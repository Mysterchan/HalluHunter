"""Command-line entry point; --dry-run never loads models or contacts an API."""

import argparse
from dataclasses import fields
import json
from .config import PipelineConfig


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--dry-run", action="store_true", help="Validate inputs and print redacted configuration"
    )
    for field in fields(PipelineConfig):
        name = field.name
        flags = ["--" + name.replace("_", "-")]
        if "_" in name:
            flags.append("--" + name)
        default = field.default
        if name == "out_file_name":
            result.add_argument(*flags, required=True)
        elif isinstance(default, bool):
            result.add_argument(*flags, action=argparse.BooleanOptionalAction, default=default)
        else:
            kind = int if name == "batch_size" else type(default) if default is not None else str
            choices = {
                "mode": ["single-hop", "multi-hop"],
                "question_type": ["wh", "yes_no", "MC"],
            }.get(name)
            result.add_argument(*flags, type=kind, default=default, choices=choices)
    return result


def main(argv=None):
    arg_parser = parser()
    args = vars(arg_parser.parse_args(argv))
    dry_run = args.pop("dry_run")
    try:
        config = PipelineConfig(**args).validate()
        if dry_run:
            print(json.dumps(config.public_dict(), indent=2))
            return 0
        from .pipeline import HalluHunter, HalluHunterMH

        pipeline = HalluHunter if config.mode == "single-hop" else HalluHunterMH
        pipeline(config=config).run()
        return 0
    except (ValueError, FileNotFoundError, ImportError) as exc:
        arg_parser.exit(2, f"halluhunter: {exc}\n")
