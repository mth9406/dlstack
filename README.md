# dlstack, deep-learning research edition

A fork of [pstack](https://github.com/cursor/plugins/tree/main/pstack) by Lauren Tan ([poteto](https://x.com/poteto)), refocused on one job: designing, implementing, training, and evaluating **LLM/VLM and diffusion/flow-matching models**, for pre-training and post-training. The upstream skills for rigorous agent work stay. The web, PR-automation, and formal-verification skills are gone. A research mode and research playbooks take their place. dlstack works on top of your existing codebase and ships no project code.

## What you get

- **`/dl-mode`**: the entry point. It matches the task to a playbook, follows the owner's research rules, and stops at approval gates before anything that spends GPU time, touches data, or leaves the machine.
- **A guard hook** ([`skills/dl-mode/hooks/`](./skills/dl-mode/hooks/README.md)) for any project. It blocks writes to raw data and reads of credential files, and asks before training launches, package installs, and git commits and pushes.
- **[`/hf-training-best-practices`](./skills/hf-training-best-practices/SKILL.md)**: rules for Accelerate loops, checkpoints, DDP vs ZeRO vs FSDP, MLflow, TRL, PEFT, diffusers, and speed.
- The upstream skills and principles: `architect`, `arena`, `swarm`, `interrogate`, `how`, `why`, `teach`, `benchmark-checklist`, `show-me-your-work`, `unslop`, `technical-writing`, and the rest.

## Install

**Claude Code, as personal skills (simplest).** Clone the repository and link its skills and agents into `~/.claude/`. Commands have no prefix (`/dl-mode`), and `git pull` updates them.

```bash
git clone https://github.com/mth9406/dlstack.git ~/dlstack
mkdir -p ~/.claude/skills ~/.claude/agents
ln -s ~/dlstack/skills/* ~/.claude/skills/
ln -s ~/dlstack/agents/*.md ~/.claude/agents/
```

Link every skill, not a subset, because `dl-mode` finds the others at `../<name>/SKILL.md`. Start a new Claude Code session after linking.

**Claude Code, as a plugin.** This repository is also its own plugin marketplace: `claude plugin marketplace add mth9406/dlstack`, then `claude plugin install dlstack@dlstack`. Commands then take the plugin prefix, such as `/dlstack:dl-mode`. Use one install method, not both, or every skill appears twice.

[`docs/harness/claude-code.md`](./docs/harness/claude-code.md) maps the Cursor names that remain in some skills.

**Cursor.** Load this folder as a plugin. [`.cursor-plugin/plugin.json`](./.cursor-plugin/plugin.json) points at `skills/` and `agents/`.

## Start

1. Run [`/setup-dlstack`](./skills/setup-dlstack/SKILL.md) once to pick a model for each role and a reasoning budget.
2. In your project, install the [guard hook](./skills/dl-mode/hooks/README.md).
3. Type `/dl-mode` with a goal and a check that can pass or fail.

```
/dl-mode SFT <checkpoint@revision> with LoRA on <data>. 3 seeds. compare against the base on <val metric>.
```

Unsure which skill or playbook fits? Ask [`/dl-help`](./skills/dl-help/SKILL.md).

## Research rules

[`dl-mode`](./skills/dl-mode/SKILL.md) holds the full list. They hold in any codebase. In the first session on a project, `/dl-mode` maps each rule to what the project already has and names the rules nothing enforces there.

- Report only widely used metrics with a fixed implementation and protocol. Discuss any new one first.
- Raw data never changes. Hub models and datasets are pinned to a commit.
- Datasets and baselines are cited once, in the bibliography.
- Experiment settings are written at paper level and derived from saved configs.
- Entry points, library code, configs, and outputs are separate. Model, objective, optimizer, scheduler, data, and reward live in separate files, selected by config.
- Code follows verl's format: modules registered by name, Google-style docstrings (`Args:`, `Returns:`, `Note:`), and the official implementation used and cited by permalink whenever one exists.
- Main holds production code. An ablation that fits as a config switch goes on main, defaulting to the baseline. One that would dirty the code runs on an `ablation/<name>` branch, is kept as a tag, and only its results return to main. Sweeps are generated, not copied.
- The environment lives in the repo at `docker/` (Dockerfile and Makefile), with machine-specific values in a gitignored `local.mk`.
- Every run saves its config and provenance.
- Training and evaluation are as fast as the hardware allows, measured before and after each change.
- Results are mean ± std over seeds, selected on val, with the test split read once and efficiency columns in the table.

## Approval gates

`/dl-mode` asks before it adds a metric, runs the final test evaluation, writes to raw data, installs packages, launches training or evaluation, downloads models or data, deletes runs, commits, or pushes. Code changes go through the editor's diff prompt. The guard hook blocks writes to raw data and reads of credential files, and asks for confirmation on launches, installs, and git commits and pushes.

## Playbooks

| Playbook | For |
|---|---|
| [design arch](./skills/dl-mode/playbooks/design-arch.md) | a new architecture or block, with shapes, cost, and tiny-scale comparisons |
| [implement](./skills/dl-mode/playbooks/implement.md) | adding a model, objective, dataset, reward, suite, or recipe as a new file selected by config |
| [pretrain](./skills/dl-mode/playbooks/pretrain.md) | tiny, small, single-node, then multi-node pre-training, with restarts logged |
| [post-train](./skills/dl-mode/playbooks/post-train.md) | SFT, LoRA, DPO, GRPO, diffusion fine-tuning and Diffusion-DPO |
| [model eval](./skills/dl-mode/playbooks/model-eval.md) | comparable numbers, val for selection, one final test evaluation, tables |
| [speed opt](./skills/dl-mode/playbooks/speed-opt.md) | faster training or evaluation with the loss curve unchanged |
| [paper artifacts](./skills/dl-mode/playbooks/paper-artifacts.md) | settings, tables, figures, and citations traced to runs |
| [investigation](./skills/dl-mode/playbooks/investigation.md) | a read-only question |
| [bug fix](./skills/dl-mode/playbooks/bug-fix.md) | NaNs, hangs, wrong results: reproduce small, root-cause, fix |
| [perf issue](./skills/dl-mode/playbooks/perf-issue.md) | one measured slowdown or memory problem |
| [hillclimb](./skills/dl-mode/playbooks/hillclimb.md) | iterative improvement of one val metric or throughput number |
| [trace forensics](./skills/dl-mode/playbooks/trace-forensics.md) | reading a torch.profiler trace, memory snapshot, or NCCL log |
| [feature](./skills/dl-mode/playbooks/feature.md), [refactoring](./skills/dl-mode/playbooks/refactoring.md), [prototype](./skills/dl-mode/playbooks/prototype.md) | general code work |
| [autonomous run](./skills/dl-mode/playbooks/autonomous-run.md), [session pickup](./skills/dl-mode/playbooks/session-pickup.md), [pause safely](./skills/dl-mode/playbooks/pause-safely.md), [multi-phase plan](./skills/dl-mode/playbooks/multi-phase-plan.md), [opening a PR](./skills/dl-mode/playbooks/opening-a-pr.md), [authoring a skill](./skills/dl-mode/playbooks/authoring-a-skill.md) | runs, sessions, and delivery |

## Skills

| Skill | Use it when |
|---|---|
| [`/dl-mode`](./skills/dl-mode/SKILL.md) | any non-trivial research or engineering task |
| [`/dl-help`](./skills/dl-help/SKILL.md) | you're unsure which skill, playbook, or principle fits |
| [`/hf-training-best-practices`](./skills/hf-training-best-practices/SKILL.md) | writing or reviewing training and evaluation code |
| [`/architect`](./skills/architect/SKILL.md) | settling types, shapes, and module boundaries before code |
| [`/arena`](./skills/arena/SKILL.md) | several attempts at one brief, merged into the best |
| [`/swarm`](./skills/swarm/SKILL.md) | parallel workers over slices or a race, one report |
| [`/interrogate`](./skills/interrogate/SKILL.md) | different models try to break a diff |
| [`/blast-radius`](./skills/blast-radius/SKILL.md) | what a small diff could break outside itself |
| [`/how`](./skills/how/SKILL.md), [`/why`](./skills/why/SKILL.md), [`/teach`](./skills/teach/SKILL.md) | how code works, why it is shaped this way, a plain explanation |
| [`/recall`](./skills/recall/SKILL.md) | rebuild your recent context on a topic |
| [`/in-your-own-words`](./skills/in-your-own-words/SKILL.md), [`/sharpen`](./skills/sharpen/SKILL.md), [`/reframe`](./skills/reframe/SKILL.md) | check understanding, deepen a prompt, learn the expert terms |
| [`/benchmark-checklist`](./skills/benchmark-checklist/SKILL.md) | vet a throughput, latency, or MFU number |
| [`/figure-it-out`](./skills/figure-it-out/SKILL.md) | large or cross-cutting work no playbook fits |
| [`/show-me-your-work`](./skills/show-me-your-work/SKILL.md) | a decision log you can audit |
| [`/tdd`](./skills/tdd/SKILL.md) | a bug with a cheap local test |
| [`/no-comments`](./skills/no-comments/SKILL.md) | strip comments before review |
| [`/unslop`](./skills/unslop/SKILL.md), [`/technical-writing`](./skills/technical-writing/SKILL.md), [`/bro`](./skills/bro/SKILL.md) | prose: remove AI tells, write to a standard, restate plainly |
| [`/reflect`](./skills/reflect/SKILL.md), [`/correct`](./skills/correct/SKILL.md) | turn lessons and repeated corrections into structure |
| [`/setup-dlstack`](./skills/setup-dlstack/SKILL.md) | pick models per role |

Principles are one-rule skills under `skills/principle-*`. `dl-mode` indexes them and cites the ones that shaped a decision.

## Changes from upstream

- Removed: TypeScript, web UI, bot UI, catch-up video, statechart, verification and formal-verification generators, `automate-me`, the experience-first principle, the PR babysit, shipping, and autopilot playbooks, visual parity, runtime forensics, worktree cleanup, skill eval, the benny automation pack, the mirror assets, and the guide.
- Renamed: the plugin from `pstack` to `dlstack` (Claude Code commands are `/dlstack:<name>`), `setup-pstack` to `setup-dlstack`, the model settings file to `dlstack-models.md`, `poteto-mode` to `dl-mode`, `poteto-agent` to `dl-agent`, and `poteto-help` to `dl-help`.
- Autonomy became approval gates. The never-block principle now covers only reversible drafts.
- Added: the research rules, seven research playbooks, the guard hook, and `hf-training-best-practices`.
- `scripts/codex-policy.py` writes each explicit-only skill's `agents/openai.yaml`. Run it from the repository root after adding or re-marking a skill.

## License

MIT, as upstream.
