"""Command line: one subcommand per recipe, configured with YAML files in the class_path/init_args form.

    python main.py <recipe> --config configs/<recipe>/x.yaml [--section.key value ...]
    python main.py <recipe> --config configs/<recipe>/x.yaml --print_config

The resolved config is dumped before any object is built and saved into the run directory.
"""

import inspect
import sys

from jsonargparse import ActionConfigFile, ArgumentParser

from .recipes import RECIPES
from .utils.launch import LaunchContext, set_launch_context


def recipe_parser(name: str) -> ArgumentParser:
    fn = RECIPES[name]
    parser = ArgumentParser(prog=f"main.py {name}", description=(fn.__doc__ or "").strip().splitlines()[0])
    parser.add_argument("--config", action=ActionConfigFile, help="YAML config file. Later flags override it.")
    parser.add_function_arguments(fn, fail_untyped=True)
    return parser


def build_parser():
    parser = ArgumentParser(prog="main.py", description="Train or evaluate. Each recipe is a subcommand.")
    subcommands = parser.add_subcommands(required=True)
    parsers = {}
    for name in RECIPES:
        parsers[name] = recipe_parser(name)
        subcommands.add_subcommand(name, parsers[name])
    return parser, parsers


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser, parsers = build_parser()
    cfg = parser.parse_args(argv)
    name = cfg.subcommand
    sub_cfg = cfg[name]
    if "config" in sub_cfg:
        del sub_cfg["config"]
    sub = parsers[name]
    config_yaml = sub.dump(sub_cfg)
    init = sub.instantiate_classes(sub_cfg)
    kwargs = {key: init[key] for key in inspect.signature(RECIPES[name]).parameters}
    set_launch_context(LaunchContext(recipe=name, config_yaml=config_yaml, argv=[sys.argv[0], *argv]))
    RECIPES[name](**kwargs)
