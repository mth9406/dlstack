### Post-train

**You own the method choice and the comparison against the starting checkpoint.** For SFT, LoRA, preference optimization, online RL, and diffusion fine-tuning or alignment. Read the **hf-training-best-practices** skill first.

| Goal | Method | Data | Settings that matter |
|---|---|---|---|
| Learn a format or skill from demonstrations | SFT (`trl.SFTTrainer`) | prompt and completion, or messages | full or LoRA (r, alpha, target modules), packing, loss on completions only |
| Align to offline preferences | DPO (`trl.DPOTrainer`) | prompt, chosen, rejected | β, loss type, reference model (the adapter-free base under LoRA) |
| Optimize a checkable reward online (RFT) | GRPO (`trl.GRPOTrainer`) | prompts and reward functions | group size, KL β, max completion length, rollout engine |
| Adapt a diffusion model | flow-matching or DDPM fine-tuning on diffusers, LoRA optional | images, labels | r, learning rate, steps |
| Align a diffusion model to preferences | Diffusion-DPO | preferred and rejected image pairs | β |

For PPO, RLOO, and reward-based diffusion RL (DDPO, Flow-GRPO), check what the installed TRL and the project already provide. Adding a method goes through **Design arch** and **Implement**.

1. Name the starting checkpoint with its pinned revision, the behavior to change, and the registered val metric that measures it. A score from a reward model or an LLM judge is unregistered, so it needs the metric Approval gate.
2. Pick the method from the table, and find where the project already runs it.
3. Split val from train before anything else, and never read test. Convert the data to the columns TRL expects with a script that writes outside the raw-data folder.
4. Start the config from the project's existing post-training config. Check every TRL field against the installed version, and check that values overridden on the command line arrive with their types (a float, not the string `"0.04"`).
5. For GRPO, test every `RewardFn` on hand-written completions before training: a correct answer, a wrong one, a malformed one, and an empty one. Log a sample of prompts, completions, and rewards every few steps, and read them during the run. Reward hacking shows in the samples before it shows in the curve.
6. Ask to run the tiny smoke run. Then ask to run the real one over N seeds (default 3), with the GPU hours stated.
7. Evaluate the starting checkpoint and every post-trained run with the same suite, decoding settings, and seeds. Report mean ± sample std with N, and the change from the start.
8. With LoRA, save the adapter and say whether a merged copy exists. The experiment setting records r, alpha, dropout, and target modules.

**Multi-node GRPO.** Rollout generation runs in a vLLM server on GPUs separate from training. Check the option names against the installed TRL version before you write them into a config.

**Reply:** the method, the starting checkpoint, the run directory for each seed, the val metric as mean ± std against the start, the rollouts or samples you read, and any open issues.
