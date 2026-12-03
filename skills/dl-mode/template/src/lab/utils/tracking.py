"""Experiment trackers. Pick one in the config with `tracker: {class_path: ...}`.

Only the main process records. Every method is safe to call on every process.
"""

import os
from pathlib import Path
from typing import Optional


class Tracker:
    """Records nothing. Use it for throwaway runs."""

    def __init__(self):
        self._active = False

    @property
    def hf_report_to(self):
        """Value for `report_to` in Hugging Face TrainingArguments."""
        return "none"

    def start(self, *, experiment: str, run_name: str, params: dict, tags: dict, resume_id: Optional[str] = None) -> Optional[str]:
        return None

    def log_metrics(self, metrics: dict, step: int) -> None:
        pass

    def log_image(self, key: str, image, step: int) -> None:
        pass

    def log_table(self, key: str, columns: dict, step: int) -> None:
        pass

    def log_artifact(self, path: Path) -> None:
        pass

    def end(self, status: str = "FINISHED") -> None:
        pass


class MLflowTracker(Tracker):
    """MLflow on the main process.

    MLFLOW_TRACKING_URI selects the server. When it is unset, runs go to ./mlruns, which is gitignored.
    Never put the server address in a config file.

    Args:
        experiment: MLflow experiment name. Empty means the run's `experiment` field.
    """

    def __init__(self, experiment: Optional[str] = None):
        super().__init__()
        self.experiment = experiment

    @property
    def hf_report_to(self):
        return ["mlflow"]

    def start(self, *, experiment, run_name, params, tags, resume_id=None):
        import mlflow

        if not os.environ.get("MLFLOW_TRACKING_URI"):
            mlflow.set_tracking_uri((Path.cwd() / "mlruns").resolve().as_uri())
        mlflow.set_experiment(self.experiment or experiment)
        if resume_id:
            run = mlflow.start_run(run_id=resume_id)
        else:
            run = mlflow.start_run(run_name=run_name, tags=tags)
            items = [(k, str(v)[:500]) for k, v in params.items()]
            for i in range(0, len(items), 100):
                mlflow.log_params(dict(items[i : i + 100]))
        self._active = True
        return run.info.run_id

    def log_metrics(self, metrics, step):
        if self._active:
            import mlflow

            mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_image(self, key, image, step):
        if self._active:
            import mlflow

            try:
                mlflow.log_image(image, key=key, step=step)
            except TypeError:
                mlflow.log_image(image, artifact_file=f"{key}/step_{step:08d}.png")

    def log_table(self, key, columns, step):
        if self._active:
            import mlflow

            mlflow.log_table(data=columns, artifact_file=f"{key}/step_{step:08d}.json")

    def log_artifact(self, path):
        if self._active:
            import mlflow

            mlflow.log_artifact(str(path))

    def end(self, status="FINISHED"):
        if self._active:
            import mlflow

            mlflow.end_run(status=status)
            self._active = False
