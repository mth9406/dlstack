#!/usr/bin/env python3
"""Claude Code PreToolUse hook for this project.

Blocks (exit 2, reason on stderr):
  - any write, move, or delete that targets data/raw (raw data never changes);
  - reading or editing credentials: .env*, *.pem, id_rsa*, id_ed25519*, id_ecdsa*, ~/.ssh, ~/.aws, ~/.kube.
Asks the user first (permissionDecision "ask"):
  - training, evaluation, or cluster launches; the final test evaluation;
  - package installs; git commit and git push.

Shell commands are checked by their arguments and redirections. Writes hidden inside a script (python -c,
heredocs) are not visible here; the data/MANIFEST.sha256 check at the start of every run catches those.
"""

import json
import os
import re
import shlex
import sys
from pathlib import Path

PROJECT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()).resolve()
RAW = PROJECT / "data" / "raw"

SECRET_NAME = re.compile(r"^(\.env(\..*)?|.*\.pem|id_rsa.*|id_ed25519.*|id_ecdsa.*)$", re.IGNORECASE)
SECRET_DIRS = {".ssh", ".aws", ".kube"}
SECRET_IN_COMMAND = re.compile(
    r"(^|[\s'\"=/])\.env(\.[\w.-]+)?(?=$|[\s'\";|&)])|\.pem\b|\bid_(rsa|ed25519|ecdsa)\b|(~|\$HOME|\$\{HOME\}|/)\.(ssh|aws|kube)\b"
)
SEPARATORS = re.compile(r"\|\||&&|[;|\n]")
REDIRECT = re.compile(r">>?\|?\s*([^\s;|&<>]+)")

MUTATING = {"rm", "rmdir", "mv", "truncate", "shred", "chmod", "chown", "chgrp", "touch", "ln", "unlink", "mkdir"}
DESTINATION = {"cp", "rsync", "install", "scp"}
WRAPPERS = {"sudo", "command", "nohup", "time", "nice", "exec", "env"}

ASK_RULES = [
    (re.compile(r"--confirm_final_test|\bmake\b[^;&|\n]*\btest\b"), "final test-split evaluation: the test split is used once, for the reported numbers"),
    (re.compile(r"\baccelerate\s+launch\b|\btorchrun\b|\bdeepspeed\s|\bsbatch\b|\bsrun\b|launch_multinode\.sh"), "training or evaluation launch"),
    (re.compile(r"\bmain\.py\s+(lm_pretrain|diffusion_pretrain|sft|dpo|grpo|diffusion_ft|evaluate)\b(?![^\n]*(--print_config|--help|\s-h\b))"), "training or evaluation launch"),
    (re.compile(r"\bmake\b[^;&|\n]*\b(train|train-multi|slurm|eval)\b"), "training or evaluation launch"),
    (re.compile(r"\b(pip3?|uv\s+pip|conda|mamba)\s+install\b|\buv\s+(add|sync)\b|\bapt(-get)?\s+install\b"), "package install"),
    (re.compile(r"\bgit\s+(commit|push)\b"), "git commit or push"),
]


def resolve(raw: str, cwd: Path) -> Path:
    path = Path(os.path.expanduser(raw.strip().strip("'\"")))
    if not path.is_absolute():
        path = cwd / path
    return Path(os.path.normcase(os.path.abspath(path)))


def inside(path: Path, root: Path) -> bool:
    root = Path(os.path.normcase(os.path.abspath(root)))
    return path == root or root in path.parents


def touches_raw(path: Path) -> bool:
    """True for data/raw, anything inside it, and any folder that contains it."""
    return inside(path, RAW) or inside(RAW, path)


def is_secret(path: Path) -> bool:
    return bool(SECRET_NAME.match(path.name)) or bool(SECRET_DIRS & set(path.parts))


def block(reason: str) -> None:
    print(f"Blocked by .claude/hooks/guard.py: {reason}", file=sys.stderr)
    sys.exit(2)


def ask(reason: str) -> None:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "ask", "permissionDecisionReason": f"Needs your approval: {reason}."}}))
    sys.exit(0)


def words(segment: str) -> list:
    try:
        tokens = shlex.split(segment, posix=True)
    except ValueError:
        tokens = segment.split()
    while tokens and (re.match(r"^\w+=", tokens[0]) or tokens[0] in WRAPPERS):
        tokens = tokens[1:]
    return tokens


def check_bash(command: str, cwd: Path) -> None:
    if SECRET_IN_COMMAND.search(command):
        block("the command touches a credential file (.env, *.pem, SSH keys, ~/.ssh, ~/.aws, ~/.kube)")
    for segment in SEPARATORS.split(command):
        for target in REDIRECT.findall(segment):
            if inside(resolve(target, cwd), RAW):
                block("redirecting output into data/raw; raw data never changes. Write to data/processed instead.")
        tokens = words(segment)
        if not tokens:
            continue
        name, args = os.path.basename(tokens[0]), tokens[1:]
        paths = [a for a in args if not a.startswith("-")]
        if name == "cd":
            cwd = resolve(paths[0], cwd) if paths else Path.home()
        elif name in MUTATING and any(touches_raw(resolve(p, cwd)) for p in paths):
            block(f"`{name}` on data/raw; raw data never changes.")
        elif name in DESTINATION:
            dest = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-t", "--target-directory")] or paths[-1:]
            if any(inside(resolve(d, cwd), RAW) for d in dest):
                block(f"`{name}` into data/raw; raw data never changes. Copy into data/processed instead.")
        elif name in ("sed", "perl") and any(a.startswith("-i") for a in args) and any(inside(resolve(p, cwd), RAW) for p in paths):
            block("in-place edit inside data/raw.")
        elif name == "tee" and any(inside(resolve(p, cwd), RAW) for p in paths):
            block("`tee` into data/raw.")
        elif name == "dd" and any(a.startswith("of=") and inside(resolve(a[3:], cwd), RAW) for a in args):
            block("`dd` into data/raw.")
        elif name in ("tar", "unzip", "7z"):
            dest = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-C", "-d", "--directory")]
            if any(inside(resolve(d, cwd), RAW) for d in dest):
                block("extracting into data/raw. Extract into data/processed, or add new raw data by hand and rerun tools/manifest.py create --force.")
    for pattern, reason in ASK_RULES:
        if pattern.search(command):
            ask(reason)


def main() -> None:
    try:
        event = json.load(sys.stdin)
    except ValueError:
        print("guard.py: could not parse the hook input; the call was not checked", file=sys.stderr)
        sys.exit(1)
    tool, data = event.get("tool_name", ""), event.get("tool_input", {}) or {}
    cwd = Path(event.get("cwd") or PROJECT)
    if tool == "Bash":
        check_bash(data.get("command", ""), cwd)
    elif tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = resolve(data.get("file_path") or data.get("notebook_path") or "", cwd)
        if touches_raw(path):
            block("editing data/raw; raw data never changes. Write processed data to data/processed.")
        if is_secret(path):
            block("editing a credential file.")
    elif tool == "Read":
        if is_secret(resolve(data.get("file_path", ""), cwd)):
            block("reading a credential file.")
    elif tool in ("Glob", "Grep"):
        targets = [data.get("path") or "", data.get("pattern") if tool == "Glob" else "", data.get("glob") or ""]
        if any(t and SECRET_IN_COMMAND.search(" " + t) for t in targets) or (data.get("path") and is_secret(resolve(data["path"], cwd))):
            block("searching credential files.")
    sys.exit(0)


if __name__ == "__main__":
    main()
