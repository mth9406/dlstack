### Implement

**You own the module and its config surface.** For adding a model, objective, dataset, optimizer, scheduler, reward, evaluation suite, or training procedure. A change to existing behavior is Refactoring or Bug fix.

1. Find the slot: the folder, base class, and registry or config hook where modules of this kind already live in the project. Read two existing neighbors before writing a third.

   | Adding | Contract |
   |---|---|
   | Architecture | an `nn.Module`, or a new loading path next to the existing ones |
   | Loss | takes the model and a batch, returns the loss and a dict of logs |
   | Dataset | built per split; training code never reads test |
   | Optimizer, scheduler | only when torch and transformers have none |
   | Reward | deterministic, one float per completion |
   | Evaluation | reports only metrics on the project's metric list |
   | Training procedure | reachable from the project's existing entry point and config system |

   If nothing fits, run `architect` first.
2. Add a file. Don't branch inside an existing module to support the new case (rule 5). If an existing module must change, pin its behavior first per `playbooks/refactoring.md`.
3. Any switch that changes existing behavior defaults to the baseline (rule 13). Type every constructor argument and document each one the way the project's config system expects, so the option is discoverable from config.
4. Delegate the code to a `dl-agent` with the file path, the base class, the tensor shapes and dtypes, the config entry that selects it, and the check that proves it works.
5. Write a tiny config that uses the new module at offline sizes, stated as an override of an existing base config (rule 13): a local tiny model and synthetic or small local data, so the smoke run downloads nothing.
6. Check that the config parses and selects the new module without training, using the project's dry-run or print-config path if it has one. Regenerate any option listing the project keeps.
7. Test the math that has a known answer: a loss on a hand-built input, output shapes, an estimator on a known case (the **test-behavior-not-implementation** principle skill).
8. Ask to run the tiny smoke run. It passes when the loss is finite and falls, the run directory holds the resolved config and provenance, the tracker has the run, and resuming continues the curve.
9. Reread the whole diff and run **no-comments**. Then ask to commit the code, the tiny config, and any regenerated option listing together.

**Reply:** the files added, the config entry that selects the module, the tiny config path, the smoke evidence (run directory, first and last loss, resume check), and any option-listing diff.
