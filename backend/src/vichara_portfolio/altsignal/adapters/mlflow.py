from __future__ import annotations

from pathlib import Path

from mlflow import MlflowClient


class MlflowRunLogger:
    """Records reproducible AltSignal evaluation evidence in local MLflow."""

    def __init__(self, *, tracking_root: Path, experiment_name: str = "altsignal") -> None:
        tracking_root.mkdir(parents=True, exist_ok=True)
        artifact_root = tracking_root / "artifacts"
        artifact_root.mkdir(parents=True, exist_ok=True)
        self.tracking_uri = f"sqlite:///{(tracking_root.resolve() / 'mlflow.db').as_posix()}"
        self._client = MlflowClient(tracking_uri=self.tracking_uri)
        experiment = self._client.get_experiment_by_name(experiment_name)
        self._experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else self._client.create_experiment(
                experiment_name, artifact_location=artifact_root.resolve().as_uri()
            )
        )

    def log_run(
        self,
        *,
        params: dict[str, str | int | float],
        metrics: dict[str, float],
        artifact_path: Path,
    ) -> str:
        run = self._client.create_run(self._experiment_id)
        run_id = str(run.info.run_id)
        try:
            for key, value in params.items():
                self._client.log_param(run_id, key, value)
            for key, value in metrics.items():
                self._client.log_metric(run_id, key, value)
            self._client.log_artifact(run_id, str(artifact_path), artifact_path="model")
        except Exception:
            self._client.set_terminated(run_id, status="FAILED")
            raise
        self._client.set_terminated(run_id, status="FINISHED")
        return run_id
