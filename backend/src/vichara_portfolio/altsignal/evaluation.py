from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from torch import Tensor, nn

from vichara_portfolio.altsignal.domain import EvaluationResult, ForecastPoint, Snapshot

TARGET_SERIES = "usaspending.federal_obligations"
MODEL_VERSION = "altsignal-pytorch-mlp-v2"
RANDOM_SEED = 7
SEASONAL_PERIOD = 12
FEATURE_NAMES = (
    "obligations_lag_1",
    "obligations_lag_2",
    "obligations_lag_3",
    "obligations_rolling_mean_3",
    "obligations_yoy_change_pct",
    "treasury_10y_auction_high_yield_lag_1",
    "bls_cpi_lag_1",
    "bls_unemployment_rate_lag_1",
    "bls_nonfarm_payroll_growth_pct_lag_1",
)


class RunLogger(Protocol):
    def log_run(
        self,
        *,
        params: dict[str, str | int | float],
        metrics: dict[str, float],
        artifact_path: Path,
    ) -> str: ...


MacroPoint = tuple[date, date | None, float]
MacroHistory = Mapping[str, Sequence[MacroPoint]]


@dataclass(frozen=True)
class _Normalization:
    x_mean: Tensor
    x_scale: Tensor
    y_mean: Tensor
    y_scale: Tensor


class TorchObligationsEvaluator:
    """Leakage-safe monthly forecast with explicit chronological baselines.

    Every walk-forward fit only sees observations strictly before the forecast
    month. Macro features are point-in-time lookups, and their publication date
    is respected when one is available. The artifact stores scaler state so a
    checkpoint reload can be checked before the run is reported.
    """

    def __init__(
        self,
        *,
        artifact_root: Path,
        run_logger: RunLogger,
        epochs: int = 80,
        evaluation_points: int = 12,
    ) -> None:
        self._artifact_root = artifact_root
        self._run_logger = run_logger
        self._epochs = epochs
        self._evaluation_points = evaluation_points

    def evaluate(self, snapshot: Snapshot) -> EvaluationResult:
        target_series = _target_series(snapshot)
        series = sorted(
            (
                observation
                for batch in snapshot.batches
                for observation in batch.observations
                if observation.series_key == target_series
            ),
            key=lambda item: item.observed_on,
        )
        if len(series) < 12:
            raise ValueError("At least 12 monthly federal-obligation observations are required")

        dates = [item.observed_on for item in series]
        values = [item.value for item in series]
        macro_history = _macro_history(snapshot, target_series)
        train_points, validation_points, test_points = _partition_counts(len(values))
        selected_epochs = self._select_epochs(
            values=values,
            dates=dates,
            macro_history=macro_history,
            train_points=train_points,
            validation_points=validation_points,
        )
        # Score only the final chronological test partition; the earlier train and
        # validation months are reserved for fitting and epoch selection.
        evaluation_points = min(self._evaluation_points, test_points)
        evaluation_points = max(1, evaluation_points)
        first_forecast_index = len(values) - evaluation_points
        points: list[ForecastPoint] = []
        residuals: list[float] = []
        for forecast_index in range(first_forecast_index, len(values)):
            train_x, train_y = _supervised(
                values[:forecast_index],
                dates=dates[:forecast_index],
                macro_history=macro_history,
            )
            _model, predicted, _normalization = self._fit_predict(
                train_x=train_x,
                train_y=train_y,
                next_x=_features(
                    values,
                    forecast_index,
                    dates=dates,
                    macro_history=macro_history,
                ),
                epochs=selected_epochs,
            )
            actual = values[forecast_index]
            seasonal_naive = _seasonal_naive(values, forecast_index)
            residuals.append(actual - predicted)
            points.append(
                ForecastPoint(
                    trained_through=dates[forecast_index - 1],
                    forecast_for=dates[forecast_index],
                    actual=actual,
                    predicted=predicted,
                    naive_predicted=values[forecast_index - 1],
                    seasonal_naive_predicted=seasonal_naive,
                )
            )

        next_dates = dates + [_next_month(dates[-1])]
        train_x, train_y = _supervised(
            values,
            dates=dates,
            macro_history=macro_history,
        )
        final_model, next_prediction, normalization = self._fit_predict(
            train_x=train_x,
            train_y=train_y,
            next_x=_features(
                values,
                len(values),
                dates=next_dates,
                macro_history=macro_history,
            ),
            epochs=selected_epochs,
        )
        next_point = ForecastPoint(
            trained_through=dates[-1],
            forecast_for=next_dates[-1],
            actual=None,
            predicted=next_prediction,
            naive_predicted=values[-1],
            seasonal_naive_predicted=_seasonal_naive(values, len(values)),
        )
        model_errors = [
            abs(point.actual - point.predicted) for point in points if point.actual is not None
        ]
        naive_errors = [
            abs(point.actual - point.naive_predicted)
            for point in points
            if point.actual is not None
        ]
        seasonal_errors = [
            abs(
                point.actual
                - (
                    point.seasonal_naive_predicted
                    if point.seasonal_naive_predicted is not None
                    else point.naive_predicted
                )
            )
            for point in points
            if point.actual is not None
        ]
        model_mae = _mean(model_errors)
        naive_mae = _mean(naive_errors)
        seasonal_naive_mae = _mean(seasonal_errors)
        model_rmse = math.sqrt(_mean([error**2 for error in model_errors]))
        naive_rmse = math.sqrt(_mean([error**2 for error in naive_errors]))
        seasonal_naive_rmse = math.sqrt(_mean([error**2 for error in seasonal_errors]))
        directional_accuracy = _directional_accuracy(points)
        residual_scale = _standard_deviation(residuals)
        anomaly_score = abs(residuals[-1]) / residual_scale if residual_scale > 0 else 0.0

        artifact_path = self._artifact_root / snapshot.snapshot_id / "obligations-mlp.pt"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        input_dim = len(FEATURE_NAMES)
        torch.save(
            {
                "state_dict": final_model.state_dict(),
                "x_mean": normalization.x_mean,
                "x_scale": normalization.x_scale,
                "y_mean": normalization.y_mean,
                "y_scale": normalization.y_scale,
                "target_series": target_series,
                "feature_names": FEATURE_NAMES,
                "input_dim": input_dim,
                "model_version": MODEL_VERSION,
                "random_seed": RANDOM_SEED,
                "snapshot_id": snapshot.snapshot_id,
            },
            artifact_path,
        )
        next_features = _features(
            values,
            len(values),
            dates=next_dates,
            macro_history=macro_history,
        )
        checkpoint_reload_verified = _checkpoint_reload_matches(
            artifact_path=artifact_path,
            next_x=next_features,
            expected_prediction=next_prediction,
        )
        checkpoint_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        metrics = {
            "model_mae": model_mae,
            "model_rmse": model_rmse,
            "naive_mae": naive_mae,
            "naive_rmse": naive_rmse,
            "seasonal_naive_mae": seasonal_naive_mae,
            "seasonal_naive_rmse": seasonal_naive_rmse,
            "directional_accuracy": directional_accuracy,
            "latest_anomaly_score": anomaly_score,
        }
        run_id = self._run_logger.log_run(
            params={
                "model_framework": "pytorch",
                "model_type": "mlp",
                "model_version": MODEL_VERSION,
                "target_series": target_series,
                "feature_count": len(FEATURE_NAMES),
                "seasonal_period": SEASONAL_PERIOD,
                "random_seed": RANDOM_SEED,
                "configured_epochs": self._epochs,
                "selected_epochs": selected_epochs,
                "evaluation_points": evaluation_points,
                "train_points": train_points,
                "validation_points": validation_points,
                "test_points": test_points,
            },
            metrics=metrics,
            artifact_path=artifact_path,
        )
        return EvaluationResult(
            run_id=run_id,
            snapshot_id=snapshot.snapshot_id,
            model_framework="pytorch",
            target_series=target_series,
            evaluation_points=evaluation_points,
            model_mae=model_mae,
            model_rmse=model_rmse,
            naive_mae=naive_mae,
            naive_rmse=naive_rmse,
            latest_anomaly_score=anomaly_score,
            predictions=tuple(points),
            next_forecast=next_point,
            artifact_path=artifact_path,
            seasonal_naive_mae=seasonal_naive_mae,
            seasonal_naive_rmse=seasonal_naive_rmse,
            directional_accuracy=directional_accuracy,
            train_points=train_points,
            validation_points=validation_points,
            test_points=test_points,
            feature_names=FEATURE_NAMES,
            model_version=MODEL_VERSION,
            checkpoint_sha256=checkpoint_sha256,
            checkpoint_reload_verified=checkpoint_reload_verified,
        )

    def _select_epochs(
        self,
        *,
        values: Sequence[float],
        dates: Sequence[date],
        macro_history: MacroHistory,
        train_points: int,
        validation_points: int,
    ) -> int:
        """Choose a fixed epoch budget on an early chronological validation holdout.

        The final walk-forward test predictions can then use every observation available
        before each forecast, while the only hyperparameter decision is made from the
        train/validation prefix and never from the held-out test months.
        """
        if validation_points <= 0 or train_points <= 3:
            return self._epochs
        train_x, train_y = _supervised(
            values[:train_points],
            dates=dates[:train_points],
            macro_history=macro_history,
        )
        validation_indices = range(
            max(3, train_points),
            min(len(values), train_points + validation_points),
        )
        if not train_x or not list(validation_indices):
            return self._epochs
        candidate_epochs = tuple(dict.fromkeys((max(1, self._epochs // 2), self._epochs)))
        best_score = math.inf
        best_epochs = self._epochs
        for candidate in candidate_epochs:
            model, normalization = self._fit_model(
                train_x=train_x,
                train_y=train_y,
                epochs=candidate,
            )
            errors = [
                abs(
                    values[index]
                    - _predict(
                        model,
                        normalization,
                        _features(
                            values,
                            index,
                            dates=dates,
                            macro_history=macro_history,
                        ),
                    )
                )
                for index in validation_indices
            ]
            score = _mean(errors)
            if score < best_score:
                best_score = score
                best_epochs = candidate
        return best_epochs

    def _fit_predict(
        self,
        *,
        train_x: Sequence[Sequence[float]],
        train_y: Sequence[float],
        next_x: Sequence[float],
        epochs: int | None = None,
    ) -> tuple[nn.Module, float, _Normalization]:
        model, normalization = self._fit_model(
            train_x=train_x,
            train_y=train_y,
            epochs=self._epochs if epochs is None else epochs,
        )
        return model, _predict(model, normalization, next_x), normalization

    def _fit_model(
        self,
        *,
        train_x: Sequence[Sequence[float]],
        train_y: Sequence[float],
        epochs: int,
    ) -> tuple[nn.Module, _Normalization]:
        if not train_x or not train_y:
            raise ValueError("Training data must contain at least one row")
        torch.manual_seed(RANDOM_SEED)
        x = torch.tensor(train_x, dtype=torch.float32)
        y = torch.tensor(train_y, dtype=torch.float32).reshape(-1, 1)
        x_mean = x.mean(dim=0)
        x_scale = x.std(dim=0, unbiased=False).clamp_min(1e-6)
        y_mean = y.mean()
        y_scale = y.std(unbiased=False).clamp_min(1e-6)
        normalization = _Normalization(x_mean, x_scale, y_mean, y_scale)
        normalized_x = (x - x_mean) / x_scale
        normalized_y = (y - y_mean) / y_scale
        model = _new_model(x.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        loss_function = nn.MSELoss()
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = loss_function(model(normalized_x), normalized_y)
            loss.backward()
            optimizer.step()
        model.eval()
        return model, normalization


def _new_model(input_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, 16), nn.ReLU(), nn.Linear(16, 1))


def _predict(model: nn.Module, normalization: _Normalization, next_x: Sequence[float]) -> float:
    with torch.no_grad():
        candidate = torch.tensor(next_x, dtype=torch.float32)
        normalized_candidate = (candidate - normalization.x_mean) / normalization.x_scale
        normalized_prediction: Tensor = model(normalized_candidate)
        prediction = (
            normalized_prediction.item() * normalization.y_scale.item()
            + normalization.y_mean.item()
        )
    return max(0.0, prediction)


def _supervised(
    values: Sequence[float],
    *,
    dates: Sequence[date] | None = None,
    macro_history: MacroHistory | None = None,
) -> tuple[list[list[float]], list[float]]:
    return (
        [
            _features(values, index, dates=dates, macro_history=macro_history)
            for index in range(3, len(values))
        ],
        [values[index] for index in range(3, len(values))],
    )


def _target_series(snapshot: Snapshot) -> str:
    candidates = {
        observation.series_key
        for batch in snapshot.batches
        for observation in batch.observations
        if observation.series_key.startswith("usaspending.")
        and (
            observation.series_key.endswith(".obligations")
            or observation.series_key.endswith("_obligations")
        )
    }
    if TARGET_SERIES in candidates:
        return TARGET_SERIES
    if len(candidates) != 1:
        raise ValueError(f"Expected one USAspending obligations series, found {sorted(candidates)}")
    return candidates.pop()


def _macro_history(snapshot: Snapshot, target_series: str) -> dict[str, tuple[MacroPoint, ...]]:
    grouped: dict[str, list[MacroPoint]] = {}
    for batch in snapshot.batches:
        for observation in batch.observations:
            if observation.series_key == target_series:
                continue
            grouped.setdefault(observation.series_key, []).append(
                (observation.observed_on, observation.published_on, observation.value)
            )
    return {
        key: tuple(sorted(points, key=lambda point: point[0])) for key, points in grouped.items()
    }


def _features(
    values: Sequence[float],
    index: int,
    *,
    dates: Sequence[date] | None = None,
    macro_history: MacroHistory | None = None,
) -> list[float]:
    if index < 3 or index > len(values):
        raise ValueError(f"feature index {index} is outside the supported range")
    lag_1, lag_2, lag_3 = values[index - 1], values[index - 2], values[index - 3]
    rolling_mean = (lag_1 + lag_2 + lag_3) / 3
    if index >= SEASONAL_PERIOD + 1 and values[index - 1 - SEASONAL_PERIOD] != 0:
        yoy_change = (
            (lag_1 - values[index - 1 - SEASONAL_PERIOD])
            / abs(values[index - 1 - SEASONAL_PERIOD])
            * 100
        )
    else:
        # The percentage feature is undefined until a full seasonal history
        # exists; zero keeps the feature units consistent instead of mixing
        # an absolute delta into a percent column.
        yoy_change = 0.0

    cutoff = dates[index - 1] if dates is not None else None
    treasury = _latest_macro(macro_history, "treasury.10y_auction_high_yield", cutoff)
    cpi = _latest_macro(macro_history, "bls.cpi_all_urban", cutoff)
    unemployment = _latest_macro(macro_history, "bls.unemployment_rate", cutoff)
    payroll_growth = _payroll_growth(macro_history, cutoff)
    return [
        lag_1,
        lag_2,
        lag_3,
        rolling_mean,
        yoy_change,
        treasury or 0.0,
        cpi or 0.0,
        unemployment or 0.0,
        payroll_growth,
    ]


def _latest_macro(
    history: MacroHistory | None,
    key: str,
    cutoff: date | None,
) -> float | None:
    if history is None or cutoff is None:
        return None
    candidates = [
        point
        for point in history.get(key, ())
        if point[0] <= cutoff and _published_before(point, cutoff)
    ]
    return max(candidates, key=lambda point: point[0])[2] if candidates else None


def _payroll_growth(history: MacroHistory | None, cutoff: date | None) -> float:
    if history is None or cutoff is None:
        return 0.0
    points = [
        point
        for point in history.get("bls.nonfarm_payroll", ())
        if point[0] <= cutoff and _published_before(point, cutoff)
    ]
    points.sort(key=lambda point: point[0])
    if len(points) < 2 or points[-2][2] == 0:
        return 0.0
    return (points[-1][2] - points[-2][2]) / abs(points[-2][2]) * 100


def _published_before(point: MacroPoint, cutoff: date) -> bool:
    """Require an explicit vintage date for point-in-time macro features.

    A ``None`` publication date means the provider did not expose a historical
    release/vintage (currently true for BLS v1). Treating that value as always
    available would let a revised current response leak into old forecast
    timestamps, so the feature is omitted until a dated vintage is available.
    """

    return point[1] is not None and point[1] <= cutoff


def _seasonal_naive(values: Sequence[float], index: int) -> float:
    return values[index - SEASONAL_PERIOD] if index >= SEASONAL_PERIOD else values[index - 1]


def _directional_accuracy(points: Sequence[ForecastPoint]) -> float:
    comparable = [point for point in points if point.actual is not None]
    if not comparable:
        return 0.0
    # The last-value baseline is the value available at each forecast timestamp,
    # so its delta is a leakage-safe direction reference.
    correct = sum(
        _sign(cast(float, point.actual) - point.naive_predicted)
        == _sign(point.predicted - point.naive_predicted)
        for point in comparable
    )
    return correct / len(comparable)


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def _partition_counts(total: int) -> tuple[int, int, int]:
    if total < 3:
        return total, 0, 0
    train = max(1, int(total * 0.6))
    validation = max(1, int(total * 0.2))
    test = total - train - validation
    if test < 1:
        test = 1
        validation = max(1, validation - 1)
        train = total - validation - test
    return train, validation, test


def _checkpoint_reload_matches(
    *, artifact_path: Path, next_x: Sequence[float], expected_prediction: float
) -> bool:
    payload = cast(
        "dict[str, Any]", torch.load(artifact_path, map_location="cpu", weights_only=False)
    )
    input_dim = int(payload["input_dim"])
    model = _new_model(input_dim)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    candidate = torch.tensor(next_x, dtype=torch.float32)
    with torch.no_grad():
        normalized = (candidate - payload["x_mean"]) / payload["x_scale"]
        prediction = model(normalized).item() * payload["y_scale"].item() + payload["y_mean"].item()
    return math.isclose(max(0.0, prediction), expected_prediction, rel_tol=1e-6, abs_tol=1e-6)


def _next_month(value: date) -> date:
    return date(value.year + (value.month == 12), value.month % 12 + 1, 1)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _standard_deviation(values: Sequence[float]) -> float:
    average = _mean(values)
    return math.sqrt(_mean([(value - average) ** 2 for value in values]))
