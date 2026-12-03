"""Everything a run directory must hold to say what produced its numbers (rule 8)."""

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Optional

import torch
import yaml

from . import manifest
from .launch import launch_context

_ENV_PREFIXES = ("ACCELERATE_", "FSDP_", "LAB_", "NCCL_", "CUDA_VISIBLE_DEVICES", "WORLD_SIZE", "NNODES", "GPUS_PER_NODE", "SLURM_JOB_ID", "SLURM_NNODES")
_ENV_SECRET = re.compile(r"TOKEN|KEY|SECRET|PASSWORD|CREDENTIAL|ADDR|HOST|IP$", re.IGNORECASE)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def flatten(tree, prefix: str = "") -> dict:
    out = {}
    if isinstance(tree, dict):
        for key, value in tree.items():
            out.update(flatten(value, f"{prefix}{key}."))
    else:
        out[prefix.rstrip(".")] = tree
    return out


def hub_revisions(tree) -> list:
    """Every (name_or_path or path, revision) pair in the config, so the run records which Hub snapshots it used."""
    found = []
    if isinstance(tree, dict):
        if "revision" in tree:
            found.append({"source": tree.get("name_or_path") or tree.get("path"), "revision": tree["revision"]})
        for value in tree.values():
            found += hub_revisions(value)
    elif isinstance(tree, list):
        for value in tree:
            found += hub_revisions(value)
    return found


def _git(*args) -> Optional[str]:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state(run_dir: Path) -> dict:
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "note": "not a git repository or no commits yet"}
    status = _git("status", "--porcelain") or ""
    dirty = bool(status.strip())
    if dirty:
        (run_dir / "git.diff").write_text(_git("diff", "HEAD") or "", encoding="utf-8")
        untracked = [line[3:] for line in status.splitlines() if line.startswith("??")]
        (run_dir / "git.untracked.txt").write_text("\n".join(untracked) + "\n", encoding="utf-8")
    return {"commit": commit.strip(), "branch": (_git("rev-parse", "--abbrev-ref", "HEAD") or "").strip(), "dirty": dirty}


def environment() -> dict:
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    return {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda, "gpus_visible": gpus}


def frozen_requirements() -> list:
    names = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            names[name.lower()] = f"{name}=={dist.version}"
    return [names[k] for k in sorted(names)]


def launch_env() -> dict:
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(_ENV_PREFIXES) and not _ENV_SECRET.search(k)}


def write_metadata(run_dir: Path, world_size: int, resumed: bool, data_fingerprint: Optional[str]) -> dict:
    """Saves config, launch, git, environment, and data provenance into run_dir."""
    ctx = launch_context()
    stamp = utc_stamp()
    suffix = f".resume-{stamp}" if resumed else ""
    (run_dir / f"config{suffix}.yaml").write_text(ctx.config_yaml, encoding="utf-8")
    accel = os.environ.get("LAB_ACCEL_CONFIG")
    if accel and Path(accel).is_file():
        shutil.copyfile(accel, run_dir / f"accelerate{suffix}.yaml")
    (run_dir / f"requirements.freeze{suffix}.txt").write_text("\n".join(frozen_requirements()) + "\n", encoding="utf-8")
    meta = {
        "recipe": ctx.recipe,
        "argv": ctx.argv,
        "started_utc": stamp,
        "world_size": world_size,
        "nnodes": int(os.environ.get("NNODES", "1")),
        "accelerate_config": accel,
        "env": launch_env(),
        "git": git_state(run_dir),
        "system": environment(),
        "data": {"raw_manifest_sha256": data_fingerprint, "hub_revisions": hub_revisions(yaml.safe_load(ctx.config_yaml))},
    }
    (run_dir / f"meta{suffix}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def start_run(run_dir: Path, *, experiment: str, run_name: str, seed: int, resume: bool, tracker, extra_tags: Optional[dict] = None) -> None:
    """Creates the run directory, checks raw data, writes metadata, and opens the tracker run.

    Call on every process. Only the main process writes.
    """
    from accelerate import PartialState

    state = PartialState()
    already = (run_dir / "config.yaml").exists()
    if already and not resume:
        raise FileExistsError(f"{run_dir} already holds a run. Pick a new run.name, or pass --run.resume true to continue it.")
    fingerprint = manifest.check_before_run()
    state.wait_for_everyone()
    if state.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        resumed = already and resume
        meta = write_metadata(run_dir, state.num_processes, resumed, fingerprint)
        id_file = run_dir / "tracker_run_id.txt"
        resume_id = id_file.read_text().strip() if resumed and id_file.exists() else None
        tags = {"recipe": meta["recipe"], "seed": str(seed), "run_dir": run_dir.as_posix(), "git_commit": str(meta["git"].get("commit")), "git_dirty": str(meta["git"].get("dirty"))}
        tags.update(extra_tags or {})
        params = flatten(yaml.safe_load(launch_context().config_yaml))
        run_id = tracker.start(experiment=experiment, run_name=run_name, params=params, tags=tags, resume_id=resume_id)
        if run_id:
            id_file.write_text(run_id + "\n")
        tracker.log_artifact(run_dir / ("config.yaml" if not resumed else sorted(run_dir.glob("config.resume-*.yaml"))[-1].name))
    state.wait_for_everyone()
