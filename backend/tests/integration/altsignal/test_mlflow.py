from pathlib import Path

from mlflow import MlflowClient

from vichara_portfolio.altsignal.adapters.mlflow import MlflowRunLogger


def test_mlflow_logger_records_params_metrics_and_model_artifact(tmp_path: Path) -> None:
    tracking_root = tmp_path / "mlruns"
    artifact = tmp_path / "model.pt"
    artifact.write_bytes(b"pytorch-state")
    logger = MlflowRunLogger(tracking_root=tracking_root, experiment_name="altsignal-test")

    run_id = logger.log_run(
        params={"framework": "pytorch", "epochs": 10},
        metrics={"model_mae": 2.5, "naive_mae": 3.0},
        artifact_path=artifact,
    )

    run = MlflowClient(tracking_uri=logger.tracking_uri).get_run(run_id)
    assert run.data.params["framework"] == "pytorch"
    assert run.data.metrics["model_mae"] == 2.5
    assert run.info.status == "FINISHED"
