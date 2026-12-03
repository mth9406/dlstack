"""What main.py parsed, kept so a recipe can save the exact config it ran with."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LaunchContext:
    recipe: str
    config_yaml: str
    argv: list


_context: Optional[LaunchContext] = None


def set_launch_context(context: LaunchContext) -> None:
    global _context
    _context = context


def launch_context() -> LaunchContext:
    if _context is None:
        raise RuntimeError("Recipes run through main.py, which records the resolved config before the run starts.")
    return _context
