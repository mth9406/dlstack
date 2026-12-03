# Guard hook

`guard.py` is a Claude Code PreToolUse hook. It blocks writes to the raw-data folder and reads of credential
files, and it asks before training launches, package installs, and git commits and pushes. It works in any
project.

## Install in a project

```bash
mkdir -p <project>/.claude/hooks
cp guard.py <project>/.claude/hooks/
```

Merge `settings.json` into `<project>/.claude/settings.json`. If the raw data is not at `data/raw`, start the hook
command there with `export DLSTACK_RAW_DIR=<path relative to the project root>; `.

Add the project's own launch commands, such as `python train.py` or `bash scripts/run.sh`, to `ASK_RULES` in the
copied `guard.py`. Start a new Claude Code session so the hook loads.

## Limits

The hook reads shell commands by their arguments and redirections. It does not see writes inside a script
(`python -c`, heredocs), `find -delete`, `xargs rm`, or paths held in shell variables. A checksum of the raw data,
checked before each run, catches those.
