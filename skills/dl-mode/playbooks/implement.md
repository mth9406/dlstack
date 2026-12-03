### Implement

**You own the module and its config surface.** For adding a model, objective, dataset, optimizer, scheduler, reward, evaluation suite, or recipe to a project made from the template. A change to existing behavior is Refactoring or Bug fix.

1. Find the slot.

   | Adding | Folder | Contract |
   |---|---|---|
   | Architecture | `src/lab/models/` | `nn.Module`, wrapped by `Custom`; or a `ModelSpec` subclass for a new loading path |
   | Loss | `src/lab/objectives/` | `Objective`: `__call__(model, batch) -> (loss, logs)` |
   | Dataset | `src/lab/data/` | `DataSpec`: implement `_build(split)`; never bypass the test lock |
   | Optimizer, scheduler | `src/lab/optimizers/`, `src/lab/schedulers/` | only when torch and transformers have none; torch classes work through `class_path` |
   | Reward | `src/lab/rewards/` | `RewardFn`: deterministic, one float per completion |
   | Evaluation | `src/lab/eval/suites.py` | `EvalSuite`; its metrics must be in the registry |
   | Training procedure | `src/lab/recipes/` | a function with typed arguments, added to `RECIPES` |

   If nothing fits, run `architect` first.
2. Add a file. Don't branch inside an existing module to support the new case (rule 5). If an existing module must change, pin its behavior first per `playbooks/refactoring.md`.
3. Type every constructor argument and give each one a docstring line. jsonargparse rejects untyped arguments, and `configs/_options/` shows the docstring as the option's description.
4. Delegate the code to a `dl-agent` with the file path, the base class, the tensor shapes and dtypes, the `class_path` the config will use, and the check that proves it works.
5. Write a tiny config under `configs/<recipe>/` that uses the new class at offline sizes: a local tiny model and synthetic or small local data, so the smoke run downloads nothing.
6. Ask to run `make -f env/Makefile config-options` and `python main.py <recipe> --config <tiny> --print_config`. The new class and its `init_args` must appear in `configs/_options/<recipe>.yaml`, and the config must parse.
7. Test the math that has a known answer: a loss on a hand-built input, output shapes, an estimator on a known case (the **test-behavior-not-implementation** principle skill).
8. Ask to run the tiny smoke run. It passes when the loss is finite and falls, the run directory holds `config.yaml` and `meta.json`, MLflow has the run, and `--run.resume true` continues the curve.
9. Reread the whole diff and run **no-comments**. Then ask to commit the code, the tiny config, and the regenerated `configs/_options/` together.

**Reply:** the files added, the `class_path`, the tiny config path, the smoke evidence (run directory, first and last loss, resume check), and the `configs/_options/` diff.
