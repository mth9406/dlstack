import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from ..data.base import unlock_test_split
from ..eval.registry import REGISTRY
from ..eval.suites import EvalSuite
from ..utils.run_meta import start_run, utc_stamp
from ..utils.tracking import Tracker

TEST_LOG = Path("runs/test_log.tsv")


def evaluate(
    suites: list[EvalSuite],
    target_run: str,
    tracker: Tracker,
    split: Literal["val", "test"] = "val",
    confirm_final_test: bool = False,
) -> None:
    """Evaluate a trained run. Results go to <target_run>/eval/<split>-<timestamp>/results.json.

    The test split is for the final evaluation only. It needs --confirm_final_test true, which the project's
    guard hook turns into a confirmation prompt, and every test run is appended to runs/test_log.tsv.

    Args:
        suites: Evaluation suites; each reports registered metrics only.
        target_run: Run directory being evaluated, such as runs/<experiment>/<name>/seed0.
        tracker: Experiment tracker.
        split: val during development, test for the final numbers.
        confirm_final_test: Must be true when split is test.
    """
    if split == "test":
        if not confirm_final_test:
            raise PermissionError("The test split is for the final evaluation. Ask the project owner, then pass --confirm_final_test true.")
        unlock_test_split()
    target = Path(target_run)
    if not (target / "config.yaml").exists():
        raise FileNotFoundError(f"{target} is not a run directory (no config.yaml)")
    stamp = utc_stamp()
    out_dir = target / "eval" / f"{split}-{stamp}"
    experiment = target.parts[-3] if len(target.parts) >= 3 else "default"
    start_run(out_dir, experiment=experiment, run_name=f"eval/{split}/{'/'.join(target.parts[-2:])}", seed=0, resume=False, tracker=tracker, extra_tags={"split": split, "target_run": target.as_posix()})

    metrics, nonstandard, details = {}, [], {}
    for suite in suites:
        result = suite.run(split, out_dir)
        metrics.update(result.metrics)
        nonstandard += result.nonstandard
        details[type(suite).__name__] = result.details
    record = {
        "split": split,
        "target_run": target.as_posix(),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
        "nonstandard": sorted(set(nonstandard)),
        "protocol": {k: {"implementation": REGISTRY[k].implementation, **REGISTRY[k].protocol} for k in metrics},
        "details": details,
    }
    (out_dir / "results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    tracker.log_metrics({f"{split}/{k.replace('@', '_at_')}": v for k, v in metrics.items()}, 0)
    tracker.log_artifact(out_dir / "results.json")
    tracker.end()
    if split == "test":
        TEST_LOG.parent.mkdir(parents=True, exist_ok=True)
        new = not TEST_LOG.exists()
        with TEST_LOG.open("a", encoding="utf-8") as f:
            if new:
                f.write("utc\ttarget_run\tresults\tmetrics\n")
            f.write(f"{record['finished_utc']}\t{target.as_posix()}\t{(out_dir / 'results.json').as_posix()}\t{json.dumps(metrics)}\n")
    print(json.dumps({"results": (out_dir / "results.json").as_posix(), "metrics": metrics, "nonstandard": record["nonstandard"]}, indent=2))
