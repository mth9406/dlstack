---
name: dl-help
description: Guides users through dlstack setup, /dl-mode, the research project template, and picking the skill, playbook, or principle for a deep-learning research task. Type /dl-help with a question.
disable-model-invocation: true
---

# DL help

Answer the user's question about dlstack, hand them a prompt they can send, and link the file the answer came from. For a help question, don't start the work. The user asked how, and a dlstack run spends real tokens, so let them send the prompt.

A message that asks for work, such as "use dlstack to add a DiT variant", is not a help question. Read [`dl-mode`](../dl-mode/SKILL.md) and do the work under it.

This file maps questions to the skills that hold the answers. Those files own the details. Read the file you route to before you quote it, and trust it when it disagrees with this map.

## Find out what they need

Infer the need from the message. If it is still unclear, ask one multiple-choice question with these options, then answer only the section they pick:

- Get set up
- Start a research project
- Start a task with `/dl-mode`
- Pick a skill for a situation
- Fix a run that went wrong

No dlstack settings file (`~/.claude/rules/dlstack-models.md` in Claude Code, `~/.cursor/rules/dlstack-models.mdc` in Cursor) means `/setup-dlstack` hasn't run, so every role uses its default model. Mention it once, when the question is about setup or cost.

## Get set up

1. Install dlstack. The simplest way in Claude Code is to clone the repository and link `skills/*` into `~/.claude/skills/` and `agents/*.md` into `~/.claude/agents/`, as the [README](../../README.md) shows. Commands are then `/dl-mode` with no prefix. A plugin install also works and adds the `/dlstack:` prefix.
2. Run [`/setup-dlstack`](../setup-dlstack/SKILL.md). It asks for a reasoning budget, maps a model to each role, and writes the settings file, which applies to new sessions.
3. Start a project from the template (next section), then start a real task with `/dl-mode`, a goal, and a check that can pass or fail.

If cost is the worry: dlstack spends extra tokens on subagents and review panels. Rerun `/setup-dlstack` with a smaller budget, or set roles to `inherit-parent`. Save `/dl-mode` for work that needs rigor.

## Start a research project

The template is at [`dl-mode/template/`](../dl-mode/template/). Its [README](../dl-mode/template/README.md) has the layout and commands, and its [CLAUDE.md](../dl-mode/template/CLAUDE.md) maps each research rule to the code that enforces it.

1. Copy `template/` into an empty folder.
2. Put the raw data under `data/raw/`, then run `make -f env/Makefile setup`. It initializes git, installs the pre-commit hook, and writes `data/MANIFEST.sha256`.
3. Build the environment: `make -f env/Makefile build shell` for Docker, or install `env/requirements.in` on top of PyTorch.
4. Set `MLFLOW_TRACKING_URI` to the team's MLflow server, or leave it unset for `./mlruns`.
5. Run a smoke test: `make -f env/Makefile train RECIPE=lm_pretrain`, which uses `configs/lm_pretrain/tiny.yaml` and downloads nothing.
6. Copy `configs/_options/<recipe>.yaml` to start a real experiment config.

Downloads from Hugging Face Hub, Docker registries, and benchmark sites depend on the organization's allowed list. Without access, use local paths or an internal mirror (`HF_ENDPOINT`, `HF_HUB_OFFLINE=1`).

## Start a task with `/dl-mode`

`/dl-mode` matches the task to a playbook, copies its steps into the todo list, and runs other skills as the steps need them. A good prompt states the goal and how to tell it's done. It doesn't list skills. Read [`references/prompting.md`](references/prompting.md) before you help word one.

`/dl-mode` stops for approval before it adds a metric, opens the test split, touches raw data, installs packages, launches training or evaluation, downloads, commits, or pushes. Say so when a user expects it to run unattended. Approve the budget and launches up front, and expect the project's guard hook to ask again at each launch.

## Pick a skill

The default answer is `/dl-mode`. Name a skill directly when the user wants more or less of something than the playbook gives. Read the skill before you recommend it, and give one example prompt.

| The user wants to | Skill |
|---|---|
| Design, implement, train, or evaluate a model with rigor | [`/dl-mode`](../dl-mode/SKILL.md) |
| Know the rules for Accelerate loops, TRL, PEFT, diffusers, FSDP or ZeRO, MLflow, and speed | [`/hf-training-best-practices`](../hf-training-best-practices/SKILL.md) |
| Check that the agent understood their goal before it starts | [`/in-your-own-words`](../in-your-own-words/SKILL.md) |
| Get a prompt rewritten deeper before sending it | [`/sharpen`](../sharpen/SKILL.md) |
| Learn the expert terms for what they're building, with checked sources | [`/reframe`](../reframe/SKILL.md) |
| Know how code works now, or where new code should live | [`/how`](../how/SKILL.md) |
| Know why code is shaped this way, or where a number came from | [`/why`](../why/SKILL.md) |
| Understand a change or subsystem, explained plainly | [`/teach`](../teach/SKILL.md) |
| Catch up on their own recent work on a topic | [`/recall`](../recall/SKILL.md) |
| Know what a small diff could break outside itself | [`/blast-radius`](../blast-radius/SKILL.md) |
| Settle types, tensor shapes, and module boundaries before code that crosses a function | [`/architect`](../architect/SKILL.md) |
| Get several attempts at one brief, merged into the best one | [`/arena`](../arena/SKILL.md) |
| Run parallel checks over slices, or race workers | [`/swarm`](../swarm/SKILL.md) |
| Have different models review a diff and try to break it | [`/interrogate`](../interrogate/SKILL.md) |
| Fix a bug test-first when a cheap local test exists | [`/tdd`](../tdd/SKILL.md) |
| Strip comments before review | [`/no-comments`](../no-comments/SKILL.md) |
| Clean AI tells out of prose | [`/unslop`](../unslop/SKILL.md) |
| Write docs, a README, a paper section, or a commit message to a standard | [`/technical-writing`](../technical-writing/SKILL.md) |
| Hear the last reply again in plain words | [`/bro`](../bro/SKILL.md) |
| Vet a throughput, latency, or MFU number before reporting it | [`/benchmark-checklist`](../benchmark-checklist/SKILL.md) |
| Run a large or cross-cutting change, or one to review after stepping away | [`/figure-it-out`](../figure-it-out/SKILL.md) |
| Keep a decision log during a run, and review it afterward | [`/show-me-your-work`](../show-me-your-work/SKILL.md) |
| Pick a model for each role and a reasoning budget | [`/setup-dlstack`](../setup-dlstack/SKILL.md) |
| Turn what a finished task taught into skill edits | [`/reflect`](../reflect/SKILL.md) |
| Stop agents from repeating the same mistakes in this repo | [`/correct`](../correct/SKILL.md) |
| Find their way around dlstack | `/dl-help` |

If a skill directory next to this one is missing from the table, read its frontmatter and route by its description.

## Playbooks and principles

Playbooks are step lists inside `/dl-mode`, not skills, so they have no slash command. Describing the task picks one. These phrases name one directly:

- "design a new <block>" runs Design arch. "add <module>" runs Implement.
- "pretrain <model>" runs Pretrain. "SFT", "DPO", "GRPO", or "fine-tune the diffusion model" runs Post-train.
- "evaluate", "final test", or "make the results table" runs Model eval. "make training faster" runs Speed opt.
- "write the experiment setting" or "check the bib" runs Paper artifacts.
- "take over this branch" runs Session pickup. "pause safely" runs Pause safely.

The Playbooks section of [`dl-mode`](../dl-mode/SKILL.md) lists every playbook. For work that spans phases, asking `/dl-mode` for a plan runs the [Multi-phase plan playbook](../dl-mode/playbooks/multi-phase-plan.md), which writes the plan and doesn't implement it.

Principles are one-rule skills that `/dl-mode` reads and cites in its replies. Users steer with the names, as in "apply explain the number. why is MFU 18%?"

## Fix a run that went wrong

| Symptom | Fix |
|---|---|
| The agent reported a test-split number during tuning | That is test leakage. Ask it to rerun selection on val and to record the leak in the paper notes. |
| A table mixes numbers from different protocols | Ask for Model eval: one protocol per table, others tagged nonstandard. |
| The resumed run's loss jumps | Some state wasn't restored. Ask for Bug fix with the run directory. |
| Multi-node launch hangs | Ask for Bug fix with `NCCL_DEBUG=INFO` logs from every node, addresses masked. |
| The pre-commit hook fails on `configs/_options` | Run `make -f env/Makefile config-options` and commit the result with the code. |
| The agent waits for approval overnight | The approval gates stop it by design. Approve the budget up front, and start long jobs yourself before leaving. |
| A new model choice had no effect | The settings from `/setup-dlstack` apply to new sessions. Start one. |
| The reply claims success from code that only compiles | Ask for the run directory and the loss curve. That's the prove-it-works principle. |

For a run that drifts, [`references/prompting.md`](references/prompting.md) has one-line steers.

## Reply

Lead with the answer. Give at most one example prompt in a code block, adapted from [`references/recipes.md`](references/recipes.md) when one fits, then the link to that file. Keep it short unless the user asked for the whole map.
