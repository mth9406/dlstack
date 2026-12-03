"""Write the paper-level experiment setting of a run (rule 4) as Markdown and LaTeX.

Reads only what the run saved (config.yaml, meta.json, efficiency.json, trainer_args.json), so the setting
cannot drift from what ran. Implementation details (paths, workers, logging) are left out.

    python tools/make_setting.py runs/<experiment>/<name>/seed0 [--out paper/generated]
"""

import argparse
import json
import sys
from pathlib import Path

import yaml


def short(class_path) -> str:
    return str(class_path).rsplit(".", 1)[-1] if class_path else "-"


def get(tree, dotted, default=None):
    for part in dotted.split("."):
        if not isinstance(tree, dict) or part not in tree:
            return default
        tree = tree[part]
    return tree


def number(n) -> str:
    if n is None:
        return "-"
    n = float(n)
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.2f}{unit}"
    return f"{n:g}"


def kv(args: dict, keys) -> str:
    return ", ".join(f"{k}={args[k]}" for k in keys if args and args.get(k) is not None)


def model_rows(cfg, eff):
    m = cfg.get("model") or {}
    args = m.get("init_args") or {}
    kind = short(m.get("class_path"))
    if kind == "HFFromConfig":
        arch = f"{args.get('model_type')} ({kv(args.get('config') or {}, ['num_hidden_layers', 'hidden_size', 'num_attention_heads', 'num_key_value_heads', 'intermediate_size', 'vocab_size', 'max_position_embeddings'])})"
    elif kind == "Custom":
        module = args.get("module") or {}
        arch = f"{short(module.get('class_path'))} ({kv(module.get('init_args') or {}, list((module.get('init_args') or {}).keys()))})"
    elif kind in ("HFPretrained", "DiffusersPretrained"):
        rev = args.get("revision")
        arch = f"{args.get('name_or_path')}" + (f" @ {rev[:7]}" if rev else "")
    elif kind == "DiffusersFromConfig":
        arch = f"{args.get('class_name')} ({kv(args.get('config') or {}, list((args.get('config') or {}).keys()))})"
    else:
        arch = kind
    rows = [("Model", "Architecture", arch)]
    if eff.get("params_total"):
        params = number(eff["params_total"])
        if eff.get("params_trainable") and eff["params_trainable"] != eff["params_total"]:
            params += f" ({number(eff['params_trainable'])} trainable)"
        rows.append(("Model", "Parameters", params))
    lora = cfg.get("peft") or cfg.get("lora")
    if lora:
        rows.append(("Model", "LoRA", kv(lora, ["r", "lora_alpha", "lora_dropout", "target_modules"])))
    return rows


def data_rows(cfg):
    d = cfg.get("data") or {}
    args = d.get("init_args") or {}
    source = args.get("root") or args.get("path") or args.get("files") or "-"
    rows = [("Data", "Dataset", f"{short(d.get('class_path'))}: {source}" + (f" @ {args['revision'][:7]}" if args.get("revision") else ""))]
    if args.get("seq_len"):
        rows.append(("Data", "Sequence length", str(args["seq_len"])))
    if args.get("resolution"):
        rows.append(("Data", "Resolution", f"{args['resolution']}x{args['resolution']}"))
    return rows


def objective_rows(cfg):
    o = cfg.get("objective")
    if not o:
        return []
    args = dict(o.get("init_args") or {})
    base = args.pop("base", None)
    text = f"{short(o.get('class_path'))} ({kv(args, list(args.keys()))})"
    if base:
        text += f" on {short(base.get('class_path'))} ({kv(base.get('init_args') or {}, list((base.get('init_args') or {}).keys()))})"
    rows = [("Objective", "Loss", text)]
    sampling = cfg.get("sampling") or {}
    if sampling.get("steps"):
        sampler = {"FlowMatching": "Euler ODE", "DDPM": "DDIM"}.get(short((base or o).get("class_path")), "-")
        rows.append(("Objective", "Sampler (preview)", f"{sampler}, NFE={sampling['steps']}"))
    return rows


def loop_rows(cfg, eff, meta):
    rows = []
    opt = cfg.get("optimizer") or {}
    a = opt.get("init_args") or {}
    betas = a.get("betas")
    opt_text = short(opt.get("class_path")) + f" (lr={a.get('lr')}"
    if betas:
        opt_text += f", beta1={betas[0]}, beta2={betas[1]}"
    opt_text += "".join(f", {k}={a[k]}" for k in ("eps", "weight_decay", "momentum") if a.get(k) is not None) + ")"
    rows.append(("Optimization", "Optimizer", opt_text))
    sched = cfg.get("scheduler") or {}
    rows.append(("Optimization", "LR schedule", f"{short(sched.get('class_path'))} ({kv(sched.get('init_args') or {}, list((sched.get('init_args') or {}).keys()))})"))
    train = cfg.get("train") or {}
    world = meta.get("world_size", 1)
    batch = eff.get("global_batch") or train.get("micro_batch_size", 0) * train.get("grad_accum_steps", 1) * world
    seq = get(cfg, "data.init_args.seq_len")
    rows.append(("Optimization", "Global batch", f"{batch}" + (f" sequences ({number(batch * seq)} tokens)" if seq else "")))
    rows.append(("Optimization", "Training steps", str(train.get("max_steps"))))
    if seq:
        rows.append(("Optimization", "Training tokens", number(batch * seq * train.get("max_steps", 0))))
    rows.append(("Optimization", "Precision", str(train.get("mixed_precision"))))
    if train.get("max_grad_norm"):
        rows.append(("Optimization", "Gradient clipping", str(train["max_grad_norm"])))
    if train.get("ema_decay"):
        rows.append(("Optimization", "EMA decay", str(train["ema_decay"])))
    return rows


TRL_KEYS = {
    "dpo": ["beta", "loss_type", "max_length"],
    "grpo": ["num_generations", "beta", "max_completion_length", "temperature", "epsilon", "loss_type"],
    "sft": ["max_length", "packing", "completion_only_loss"],
}


def trl_rows(recipe, args, meta):
    world = meta.get("world_size", 1)
    rows = [
        ("Optimization", "Optimizer", f"{args.get('optim')} (lr={args.get('learning_rate')}, beta1={args.get('adam_beta1')}, beta2={args.get('adam_beta2')}, eps={args.get('adam_epsilon')}, weight_decay={args.get('weight_decay')})"),
        ("Optimization", "LR schedule", f"{args.get('lr_scheduler_type')} (warmup_ratio={args.get('warmup_ratio')}, warmup_steps={args.get('warmup_steps')})"),
        ("Optimization", "Global batch", str(args.get("per_device_train_batch_size", 0) * args.get("gradient_accumulation_steps", 1) * world)),
        ("Optimization", "Training length", f"{args.get('max_steps')} steps" if (args.get("max_steps") or -1) > 0 else f"{args.get('num_train_epochs')} epochs"),
        ("Optimization", "Precision", "bf16" if args.get("bf16") else "fp16" if args.get("fp16") else "fp32"),
        ("Optimization", "Gradient clipping", str(args.get("max_grad_norm"))),
    ]
    method = kv(args, TRL_KEYS.get(recipe, []))
    if method:
        rows.append(("Method", recipe.upper(), method))
    return rows


def build_rows(run: Path):
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    eff = json.loads((run / "efficiency.json").read_text(encoding="utf-8")) if (run / "efficiency.json").exists() else {}
    recipe = meta.get("recipe")
    rows = model_rows(cfg, eff) + data_rows(cfg) + objective_rows(cfg)
    if (run / "trainer_args.json").exists():
        rows += trl_rows(recipe, json.loads((run / "trainer_args.json").read_text(encoding="utf-8")), meta)
    else:
        rows += loop_rows(cfg, eff, meta)
    gpus = meta.get("system", {}).get("gpus_visible") or ["CPU"]
    rows.append(("Compute", "Hardware", f"{meta.get('world_size', 1)} processes on {meta.get('nnodes', 1)} node(s), {gpus[0]}"))
    seeds = sorted(p.name for p in run.parent.glob("seed*") if (p / "config.yaml").exists())
    rows.append(("Compute", "Seeds", f"{len(seeds)} ({', '.join(s[4:] for s in seeds)})"))
    return recipe, rows


def to_markdown(title, rows) -> str:
    lines = [f"# {title}", "", "| Group | Setting | Value |", "|---|---|---|"]
    lines += [f"| {g} | {k} | {v} |" for g, k, v in rows]
    return "\n".join(lines) + "\n"


def to_latex(title, rows) -> str:
    def esc(s):
        return str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")

    body = "\n".join(f"{esc(k)} & {esc(v)} \\\\" for _, k, v in rows)
    return f"% {title}. Generated by tools/make_setting.py; do not edit.\n\\begin{{tabular}}{{ll}}\n\\toprule\nSetting & Value \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="run directory, such as runs/<experiment>/<name>/seed0")
    parser.add_argument("--out", type=Path, default=Path("paper/generated"))
    args = parser.parse_args()
    recipe, rows = build_rows(args.run)
    experiment, name = args.run.parts[-3], args.run.parts[-2]
    title = f"Experiment setting: {experiment}/{name} ({recipe})"
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"setting_{experiment}_{name}"
    stem.with_suffix(".md").write_text(to_markdown(title, rows), encoding="utf-8")
    stem.with_suffix(".tex").write_text(to_latex(title, rows), encoding="utf-8")
    print(to_markdown(title, rows))
    print(f"wrote {stem}.md and {stem}.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
