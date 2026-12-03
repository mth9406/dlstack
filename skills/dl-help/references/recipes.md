# Prompts worth copying

Swap in the real paths, models, and done checks. Informal wording works.

## Understand

- `/in-your-own-words <long or messy ask>`
- `/sharpen <the prompt you're about to send>`
- `/dl-mode investigate why val loss plateaus at step <n> in runs/<exp>/<name>. give me what we know, which logs you read, and your best hypotheses. don't change any code yet.`
- `use /how to understand how the diffusion_ft recipe builds the reference model. then /why it's done that way.`
- `/recall my work on <topic> from last week.`
- `/dl-mode take over this branch. read the decision log, find what's done, and continue. don't redo finished work.`

## Design and implement

- `/dl-mode design a <block> variant for the DiT. compare it to adaLN-Zero at tiny scale on the same data and seeds. val loss and throughput. let me approve the GPU time first.`
- `/dl-mode add <objective> as a new objective. tiny config, regenerate configs/_options, smoke run after I approve.`
- `/dl-mode add <dataset> under data/. raw stays untouched, processing writes to data/processed. pin the hub revision. draft the bib entry.`
- `/dl-mode we need <feature>. /architect it first, tensor shapes included. let me review before code.`
- `/arena implement <module> from this spec. three attempts, merge the best.`

## Train

- `/dl-mode pretrain <model config> on <data>. tiny smoke, then single node, then tell me what to run on the cluster. budget <n> GPU hours.`
- `/dl-mode SFT <checkpoint@revision> with LoRA on <data>. 3 seeds. compare against the base on <val metric>.`
- `/dl-mode GRPO on <task> with an exact-match reward. test the reward on hand-written completions first. log rollouts and read them.`
- `/dl-mode Diffusion-DPO on <pairs>. beta <x>. LoRA. compare to the starting model on val.`
- `/dl-mode training throughput is <n> tokens/s on <hardware>. profile it, fix the measured cause, show before and after with the loss curve unchanged.`

## Evaluate and write

- `/dl-mode evaluate runs/<exp>/* on val with the registered metrics. mean ± std over seeds. no test split.`
- `/dl-mode the model is frozen. run the final test evaluation after asking me, then build the LaTeX table with efficiency columns.`
- `/dl-mode write the experiment setting for runs/<exp>/<name>/seed0 and check references.bib. list every entry still marked TODO verify.`
- `/interrogate the diff, skeptically. no nitpicks unless it's a real bug, a leak of test data, or a change to the training math.`

## Away and back

- `/dl-mode im stepping away. <goal>. done means <checks>. keep a decision log. code and analysis only, I'll approve launches when I'm back.`
- `/show-me-your-work catch me up on what you did.` Read its Attention section first.
- `/reflect capture what we learned so the next run doesn't repeat it.` Approve only edits that change a future decision.
- `/bro` restates the last reply in plain words.
