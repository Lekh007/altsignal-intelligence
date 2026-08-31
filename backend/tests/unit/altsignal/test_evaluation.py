from datetime import UTC, date, datetime
from pathlib import Path

from vichara_portfolio.altsignal.domain import (
    Observation,
    Sector,
    Snapshot,
    SourceBatch,
    SourceStatus,
)
from vichara_portfolio.altsignal.evaluation import TorchObligationsEvaluator, _features
from vichara_portfolio.shared.provenance import SourceRef


class RecordingRunLogger:
    def __init__(self) -> None:
        self.params: dict[str, str | int | float] = {}
        self.metrics: dict[str, float] = {}
        self.artifact_path: Path | None = None

    def log_run(
        self,
        *,
        params: dict[str, str | int | float],
        metrics: dict[str, float],
        artifact_path: Path,
    ) -> str:
        self.params = params
        self.metrics = metrics
        self.artifact_path = artifact_path
        return "mlflow-run-1"


def test_torch_evaluator_walks_forward_against_a_naive_baseline(tmp_path: Path) -> None:
    logger = RecordingRunLogger()
    evaluator = TorchObligationsEvaluator(
        artifact_root=tmp_path,
        run_logger=logger,
        epochs=40,
        evaluation_points=6,
    )

    result = evaluator.evaluate(_snapshot())

    assert result.run_id == "mlflow-run-1"
    assert result.model_framework == "pytorch"
    assert result.evaluation_points == 6
    assert result.model_mae >= 0
    assert result.naive_mae >= 0
    assert result.seasonal_naive_mae >= 0
    assert 0.0 <= result.directional_accuracy <= 1.0
    assert result.train_points + result.validation_points + result.test_points == 32
    assert "treasury_10y_auction_high_yield_lag_1" in result.feature_names
    assert result.checkpoint_reload_verified is True
    assert result.checkpoint_sha256 is not None
    assert len(result.predictions) == 6
    assert all(point.trained_through < point.forecast_for for point in result.predictions)
    assert result.next_forecast.forecast_for == date(2026, 9, 1)
    assert result.artifact_path.exists()
    assert logger.params["target_series"] == "usaspending.federal_obligations"
    assert logger.metrics["model_mae"] == result.model_mae
    assert logger.metrics["seasonal_naive_mae"] == result.seasonal_naive_mae
    assert logger.artifact_path == result.artifact_path


def test_features_use_only_macro_values_published_by_the_forecast_timestamp() -> None:
    values = [100.0 + index for index in range(15)]
    dates = [date(2025, month, 1) for month in range(1, 13)] + [
        date(2026, 1, 1),
        date(2026, 2, 1),
        date(2026, 3, 1),
    ]
    history = {
        "bls.cpi_all_urban": (
            (date(2026, 1, 1), date(2026, 2, 15), 999.0),
            (date(2025, 12, 1), date(2026, 1, 10), 321.0),
        )
    }

    features = _features(values, 14, dates=dates, macro_history=history)

    assert features[6] == 321.0


def test_features_exclude_macro_values_without_a_known_publication_vintage() -> None:
    values = [100.0 + index for index in range(15)]
    dates = [date(2025, month, 1) for month in range(1, 13)] + [
        date(2026, 1, 1),
        date(2026, 2, 1),
        date(2026, 3, 1),
    ]
    history = {
        "bls.cpi_all_urban": (
            (date(2026, 1, 1), None, 999.0),
            (date(2025, 12, 1), date(2026, 1, 10), 321.0),
        )
    }

    features = _features(values, 14, dates=dates, macro_history=history)

    assert features[6] == 321.0


def _snapshot() -> Snapshot:
    retrieved_at = datetime(2026, 8, 30, tzinfo=UTC)
    source = SourceRef(
        source_name="usaspending",
        source_url="https://api.usaspending.gov/api/v2/search/spending_over_time/",
        retrieved_at=retrieved_at,
    )
    observations = tuple(
        Observation(
            series_key="usaspending.federal_obligations",
            observed_on=date(2024 + (month - 1) // 12, (month - 1) % 12 + 1, 1),
            published_on=None,
            value=100.0 + month * 4.0 + (month % 3) * 2.0,
            unit="USD",
            source=source,
        )
        for month in range(1, 33)
    )
    return Snapshot(
        snapshot_id="snapshot-eval",
        sector=Sector(code="541330", name="Engineering Services"),
        as_of_date=date(2026, 8, 30),
        batches=(
            SourceBatch(
                source_name="usaspending",
                observations=observations,
                documents=(),
                source=source,
                caveat="Transactions can be revised.",
            ),
        ),
        sources=(
            SourceStatus(
                source_name="usaspending",
                status="succeeded",
                observation_count=len(observations),
                document_count=0,
                retrieved_at=retrieved_at,
                caveat="Transactions can be revised.",
            ),
        ),
    )
