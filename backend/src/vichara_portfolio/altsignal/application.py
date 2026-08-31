from __future__ import annotations

from datetime import date
from typing import Protocol

from sqlalchemy.orm import Session, sessionmaker

from vichara_portfolio.altsignal.adapters.repository import AltSignalRepository
from vichara_portfolio.altsignal.briefing import ResearchBrief
from vichara_portfolio.altsignal.domain import EvaluationResult, RefreshResult, Sector, Snapshot
from vichara_portfolio.altsignal.ports import SourceAdapter
from vichara_portfolio.altsignal.service import AltSignalService, _snapshot_id


class Evaluator(Protocol):
    def evaluate(self, snapshot: Snapshot) -> EvaluationResult: ...


class BriefGenerator(Protocol):
    def brief(
        self,
        *,
        snapshot: Snapshot,
        evaluation: EvaluationResult,
        question: str,
    ) -> ResearchBrief: ...


class AltSignalApplication:
    """Composes the three public interfaces over short-lived SQL sessions."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        adapters: tuple[SourceAdapter, ...],
        evaluator: Evaluator,
        brief_service: BriefGenerator,
        snapshot_namespace: str = "default",
    ) -> None:
        self._session_factory = session_factory
        self._adapters = adapters
        self._evaluator = evaluator
        self._brief_service = brief_service
        self._snapshot_namespace = snapshot_namespace
        self._evaluations: dict[str, EvaluationResult] = {}

    def refresh(self, *, sector: Sector, as_of_date: date) -> RefreshResult:
        with self._session_factory() as session, session.begin():
            service = AltSignalService(
                adapters=self._adapters,
                repository=AltSignalRepository(session),
                snapshot_namespace=self._snapshot_namespace,
            )
            return service.refresh(sector=sector, as_of_date=as_of_date)

    def evaluate(
        self,
        *,
        snapshot_id: str | None = None,
        sector: Sector | None = None,
        as_of_date: date | None = None,
    ) -> EvaluationResult:
        with self._session_factory() as session, session.begin():
            repository = AltSignalRepository(session)
            snapshot = self._resolve_snapshot(
                repository, snapshot_id=snapshot_id, sector=sector, as_of_date=as_of_date
            )
            result = self._evaluator.evaluate(snapshot)
            repository.save_evaluation(result)
        self._evaluations[snapshot.snapshot_id] = result
        return result

    def brief(
        self,
        *,
        snapshot_id: str | None = None,
        sector: Sector | None = None,
        as_of_date: date | None = None,
        question: str,
    ) -> ResearchBrief:
        with self._session_factory() as session, session.begin():
            repository = AltSignalRepository(session)
            snapshot = self._resolve_snapshot(
                repository, snapshot_id=snapshot_id, sector=sector, as_of_date=as_of_date
            )
            evaluation = self._evaluations.get(snapshot.snapshot_id)
            if evaluation is None:
                evaluation = repository.get_latest_evaluation(snapshot.snapshot_id)
            if evaluation is None:
                evaluation = self._evaluator.evaluate(snapshot)
                repository.save_evaluation(evaluation)
                self._evaluations[snapshot.snapshot_id] = evaluation
            result = self._brief_service.brief(
                snapshot=snapshot,
                evaluation=evaluation,
                question=question,
            )
            result = repository.save_brief(result, snapshot_id=snapshot.snapshot_id)
        return result

    def snapshot(self, snapshot_id: str) -> Snapshot:
        with self._session_factory() as session:
            snapshot = AltSignalRepository(session).get(snapshot_id)
        if snapshot is None:
            raise ValueError(f"No AltSignal snapshot with id {snapshot_id}")
        return snapshot

    def _resolve_snapshot(
        self,
        repository: AltSignalRepository,
        *,
        snapshot_id: str | None,
        sector: Sector | None,
        as_of_date: date | None,
    ) -> Snapshot:
        if snapshot_id:
            snapshot = repository.get(snapshot_id)
        elif sector is not None and as_of_date is not None:
            # Prefer the namespace-qualified identity so a fixture row cannot
            # shadow a live row with the same sector/date. The legacy lookup is
            # retained for snapshots written before namespace-qualified IDs.
            expected_id = _snapshot_id(sector, as_of_date, self._snapshot_namespace)
            snapshot = repository.get(expected_id)
            if snapshot is None and self._snapshot_namespace == "default":
                snapshot = repository.get_by_sector_date(
                    sector_code=sector.code, as_of_date=as_of_date
                )
        else:
            raise ValueError("Provide snapshot_id or both sector and as_of_date")
        if snapshot is None:
            identifier = snapshot_id or f"{sector.code if sector else 'sector'}:{as_of_date}"
            raise ValueError(f"No AltSignal snapshot with id {identifier}")
        return snapshot
