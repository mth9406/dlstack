"""Generate configs/_options/<recipe>.yaml: every option a recipe accepts, from the code itself.

Active values come from configs/<recipe>/tiny.yaml where it sets them, and from defaults elsewhere, so each
generated file is a valid config. Comments give each option's type and help, the classes that fit each
class_path with their arguments, and, for TRL recipes, every trainer_args field.

    python tools/gen_config_options.py           # write the files
    python tools/gen_config_options.py --check   # exit 1 if a file is missing or stale (pre-commit)
"""

import argparse
import collections.abc
import dataclasses
import importlib
import inspect
import pkgutil
import re
import sys
import typing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import yaml  # noqa: E402

import lab  # noqa: E402
from lab.cli import recipe_parser  # noqa: E402
from lab.data.base import DataSpec  # noqa: E402
from lab.eval.suites import EvalSuite  # noqa: E402
from lab.models.base import ModelSpec, ProcessorSpec  # noqa: E402
from lab.objectives.base import Objective  # noqa: E402
from lab.recipes import RECIPES  # noqa: E402
from lab.rewards import RewardFn  # noqa: E402
from lab.utils.tracking import Tracker  # noqa: E402

OUT = ROOT / "configs" / "_options"
MISSING = object()
REQUIRED = object()
TRL_RESERVED = {"output_dir", "seed", "report_to"}

HOME = {
    ModelSpec: "lab.models",
    ProcessorSpec: "lab.models",
    torch.nn.Module: "lab.models",
    DataSpec: "lab.data",
    Objective: "lab.objectives",
    Tracker: "lab.utils.tracking",
    RewardFn: "lab.rewards",
    EvalSuite: "lab.eval",
    torch.optim.Optimizer: "lab.optimizers",
    torch.optim.lr_scheduler.LRScheduler: "lab.schedulers",
}
NOT_CONCRETE = {"ModelSpec", "ProcessorSpec", "DataSpec", "Objective", "DenoisingObjective", "RewardFn", "EvalSuite"}
BUILTIN = {
    torch.optim.Optimizer: ["torch.optim.AdamW", "torch.optim.Adam", "torch.optim.SGD"],
    torch.optim.lr_scheduler.LRScheduler: ["torch.optim.lr_scheduler.CosineAnnealingLR", "torch.optim.lr_scheduler.LinearLR", "torch.optim.lr_scheduler.ConstantLR"],
}
PUBLIC = ("lab.models", "lab.data", "lab.objectives", "lab.schedulers", "lab.optimizers", "lab.rewards", "lab.eval", "lab.utils.tracking")


def import_everything() -> None:
    for info in pkgutil.walk_packages(lab.__path__, "lab."):
        importlib.import_module(info.name)


def resolve(path: str):
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def public_name(cls) -> str:
    for pkg in PUBLIC:
        mod = sys.modules.get(pkg)
        if mod is not None and getattr(mod, cls.__name__, None) is cls:
            return f"{pkg}.{cls.__name__}"
    return f"{cls.__module__}.{cls.__name__}"


def subclasses(cls) -> set:
    found = set()
    for sub in cls.__subclasses__():
        found.add(sub)
        found |= subclasses(sub)
    return found


def class_base(t):
    """The base class a class_path must subclass, or None when t is not a class_path type."""
    if inspect.isclass(t) and not dataclasses.is_dataclass(t):
        for base in HOME:
            if issubclass(t, base):
                return base
    return None


def candidates(t) -> list:
    base = class_base(t)
    home = HOME[base]
    found = {public_name(c) for c in subclasses(t) | {t} if c.__module__.startswith(home) and not c.__name__.startswith("_") and c.__name__ not in NOT_CONCRETE}
    return sorted(found | set(BUILTIN.get(t, [])))


def unwrap_optional(t):
    if typing.get_origin(t) is typing.Union:
        args = [a for a in typing.get_args(t) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return t, False


def callable_return(t):
    if typing.get_origin(t) is collections.abc.Callable:
        return typing.get_args(t)[-1]
    return None


def describe(t) -> str:
    text = t.__name__ if inspect.isclass(t) else repr(t)
    text = re.sub(r"<class '([\w.]+)'>", r"\1", text).replace("typing.", "")
    return re.sub(r"(?:[A-Za-z_]\w*\.)+([A-Za-z_]\w*)", r"\1", text)


def doc_args(obj) -> dict:
    out, current, active = {}, None, False
    for line in (inspect.getdoc(obj) or "").splitlines():
        if line.strip() in ("Args:", "Arguments:"):
            active = True
            continue
        if not active:
            continue
        if not line.strip() or not line.startswith(" "):
            active, current = False, None
            continue
        m = re.match(r"^ {4}(\w+)(?: \(.*?\))?:\s*(.*)$", line)
        if m:
            current = m.group(1)
            out[current] = m.group(2).strip()
        elif current:
            out[current] += " " + line.strip()
    return out


def plain(value):
    """(True, value) when value can be written as YAML; tuples become lists."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True, value
    if isinstance(value, (list, tuple)):
        items = [plain(v) for v in value]
        return all(ok for ok, _ in items), [v for _, v in items]
    if isinstance(value, dict):
        items = {k: plain(v) for k, v in value.items()}
        return all(ok for ok, _ in items.values()), {k: v for k, (_, v) in items.items()}
    return False, value


def scalar(value) -> str:
    text = yaml.safe_dump(value, default_flow_style=True, width=10**9, allow_unicode=True).strip()
    return text[:-3].strip() if text.endswith("...") else text


def comment(type_text: str, help_text) -> str:
    text = f"  # {type_text}"
    if help_text:
        help_text = " ".join(str(help_text).split())
        text += f" | {help_text[:220]}"
    return text


def placeholder(t):
    t, _ = unwrap_optional(t)
    if typing.get_origin(t) is typing.Literal:
        return typing.get_args(t)[0]
    return {str: "CHANGE_ME", int: 0, float: 0.0, bool: False}.get(t, [] if typing.get_origin(t) is list else None)


def init_params(cls, skip_first: bool) -> list:
    params = [p for name, p in inspect.signature(cls.__init__).parameters.items() if name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    return params[1:] if skip_first else params


def hints_of(obj) -> dict:
    try:
        return typing.get_type_hints(obj)
    except Exception:
        return {}


def signature_summary(path: str, skip_first: bool) -> str:
    cls = resolve(path)
    parts = []
    for p in init_params(cls, skip_first):
        if p.default is p.empty:
            parts.append(p.name)
        else:
            ok, value = plain(p.default)
            parts.append(f"{p.name}={scalar(value) if ok else '...'}")
    return f"{path}({', '.join(parts)})"


class Writer:
    def __init__(self):
        self.lines = []

    def param(self, key, t, default, example, help_text, indent):
        pad = " " * indent
        t0, optional = unwrap_optional(t)
        value = example if example is not MISSING else default
        ret = callable_return(t0)
        item = typing.get_args(t0)[0] if typing.get_origin(t0) is list and typing.get_args(t0) else None

        if dataclasses.is_dataclass(t0):
            self.dataclass(key, t, t0, value, help_text, indent)
        elif class_base(ret or t0) is not None:
            target = ret or t0
            choices = candidates(target)
            if value in (None, REQUIRED, MISSING):
                if optional or value is None:
                    self.lines.append(f"{pad}{key}: null" + comment(describe(t), help_text))
                    self.lines.append(f"{pad}  # choices: {', '.join(choices)}")
                    return
                value = {"class_path": choices[0]}
            self.lines.append(f"{pad}{key}:" + comment(describe(t), help_text))
            self.choices(value["class_path"], choices, ret is not None, indent + 2)
            self.instance(value, ret is not None, indent + 2)
        elif item is not None and class_base(item) is not None:
            choices = candidates(item)
            items = value if isinstance(value, list) else []
            self.lines.append(f"{pad}{key}:" + (" []" if not items else "") + comment(describe(t), help_text))
            self.choices(None, choices, False, indent + 2)
            for element in items:
                start = len(self.lines)
                self.instance(element, False, indent + 4)
                self.lines[start] = " " * (indent + 2) + "- " + self.lines[start].lstrip()
        else:
            if value in (REQUIRED, MISSING):
                value = placeholder(t)
            ok, written = plain(value)
            if ok:
                self.lines.append(f"{pad}{key}: {scalar(written)}" + comment(describe(t), help_text))
            else:
                self.lines.append(f"{pad}# {key}: {value!r}" + comment(describe(t), help_text))

    def choices(self, chosen, choices, skip_first, indent):
        pad = " " * indent
        others = [c for c in choices if c != chosen]
        if others:
            self.lines.append(f"{pad}# other classes for this slot:")
            self.lines += [f"{pad}#   {signature_summary(c, skip_first)}" for c in others]

    def instance(self, value, skip_first, indent):
        pad = " " * indent
        path = value["class_path"]
        cls = resolve(path)
        self.lines.append(f"{pad}class_path: {path}")
        params = init_params(cls, skip_first)
        if not params:
            return
        given = value.get("init_args") or {}
        hints, docs = hints_of(cls.__init__), doc_args(cls)
        self.lines.append(f"{pad}init_args:")
        for p in params:
            default = REQUIRED if p.default is p.empty else p.default
            self.param(p.name, hints.get(p.name, p.annotation), default, given.get(p.name, MISSING), docs.get(p.name), indent + 2)

    def dataclass(self, key, t, cls, value, help_text, indent):
        pad = " " * indent
        hints = hints_of(cls)
        if value is None:
            self.lines.append(f"{pad}{key}: null" + comment(describe(t), help_text))
            for f in dataclasses.fields(cls):
                default = f.default if f.default is not dataclasses.MISSING else None
                self.lines.append(f"{pad}#   {f.name}: {scalar(plain(default)[1])}" + comment(describe(hints.get(f.name, f.type)), f.metadata.get("help")))
            return
        self.lines.append(f"{pad}{key}:" + comment(describe(t), help_text or (inspect.getdoc(cls) or "").splitlines()[0]))
        for f in dataclasses.fields(cls):
            if isinstance(value, dict):
                sub_example = value.get(f.name, MISSING)
                sub_default = f.default if f.default is not dataclasses.MISSING else REQUIRED
            else:
                sub_example, sub_default = MISSING, getattr(value, f.name)
            self.param(f.name, hints.get(f.name, f.type), sub_default, sub_example, f.metadata.get("help"), indent + 2)

    def trainer_args(self, config_name, example, help_text):
        import transformers
        import trl

        cfg = getattr(trl, config_name)
        inherited_names = {f.name for f in dataclasses.fields(transformers.TrainingArguments)}
        given = example if isinstance(example, dict) else {}
        self.lines.append("trainer_args:" + (" {}" if not given else "") + comment(f"dict of trl.{config_name} fields", help_text))
        for k, v in given.items():
            self.lines.append(f"  {k}: {scalar(plain(v)[1])}")
        fields = [f for f in dataclasses.fields(cfg) if f.name not in TRL_RESERVED and not f.name.startswith("_")]
        own = [f for f in fields if f.name not in inherited_names]
        inherited = [f for f in fields if f.name in inherited_names]
        for title, group in ((f"fields defined by trl.{config_name}", own), (f"fields shared with transformers.TrainingArguments (defaults as set by trl.{config_name})", inherited)):
            self.lines.append(f"  # --- {title} ---")
            for f in group:
                if f.default is not dataclasses.MISSING:
                    default = f.default
                elif f.default_factory is not dataclasses.MISSING:
                    default = f.default_factory()
                else:
                    default = None
                ok, written = plain(default)
                shown = scalar(written) if ok else repr(default)
                self.lines.append(f"  #   {f.name}: {shown}" + comment(describe(f.type) if not isinstance(f.type, str) else f.type, f.metadata.get("help")))


def generate(name: str) -> str:
    fn = RECIPES[name]
    example_path = ROOT / "configs" / name / "tiny.yaml"
    example = yaml.safe_load(example_path.read_text(encoding="utf-8")) if example_path.exists() else {}
    hints, docs = hints_of(fn), doc_args(fn)
    w = Writer()
    w.lines += [
        f"# Options for `python main.py {name}`. Generated by tools/gen_config_options.py from the code; do not edit.",
        f"# Active values come from configs/{name}/tiny.yaml where it sets them, and from the defaults elsewhere.",
        "# Each comment gives the type and help. Class slots list the other classes that fit, with their arguments.",
        "",
    ]
    for p in inspect.signature(fn).parameters.values():
        default = REQUIRED if p.default is p.empty else p.default
        given = example.get(p.name, MISSING)
        if p.name == "trainer_args" and getattr(fn, "trainer_config", None):
            w.trainer_args(fn.trainer_config, given if given is not MISSING else default, docs.get(p.name))
        else:
            w.param(p.name, hints.get(p.name, p.annotation), default, given, docs.get(p.name), 0)
    text = "\n".join(w.lines) + "\n"
    recipe_parser(name).parse_string(text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit 1 if a generated file is missing or stale")
    args = parser.parse_args()
    import_everything()
    stale = []
    for name in RECIPES:
        text = generate(name)
        path = OUT / f"{name}.yaml"
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            stale.append(path)
            if not args.check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
    known = {f"{n}.yaml" for n in RECIPES}
    extra = [p for p in OUT.glob("*.yaml") if p.name not in known] if OUT.exists() else []
    for p in extra:
        stale.append(p)
        if not args.check:
            p.unlink()
    for p in stale:
        print(f"{'stale' if args.check else 'updated'}: {p.relative_to(ROOT).as_posix()}")
    print(f"{len(RECIPES)} recipes, {len(stale)} {'stale' if args.check else 'changed'}")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
