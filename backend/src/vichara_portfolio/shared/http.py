"""Resilient HTTP client with bounded retries, provenance capture, and a
process-local rate limiter for SEC's 8 req/s self-imposed ceiling (design
doc section 3, SEC access policy - below the published 10 req/s limit).

Retries never mask a content-type mismatch: that is a business-logic
error (wrong endpoint, unexpected redirect to an HTML error page), not a
transient one, and retrying it wastes the retry budget on something that
will never change.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from vichara_portfolio.shared.provenance import SourceRef

DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_SECONDS = 0.5
SEC_REQUESTS_PER_SECOND = 8.0


class ContentTypeError(Exception):
    """A response's Content-Type did not match what was expected. Never retried."""


class RetriesExhaustedError(Exception):
    """All retry attempts failed."""


class IdempotencyRequiredError(Exception):
    """A POST was issued without an explicit idempotent=True/False decision."""


@dataclass(frozen=True)
class HttpResult:
    payload: Any
    source: SourceRef
    # Disk-cache hits are still fully provenance-bearing, but callers that
    # enforce source request budgets can distinguish them from a live request.
    from_cache: bool = False


class SecRateLimiter:
    """Process-local token-bucket limiter, one call gate per process.

    Not distributed - this is why the design doc requires SEC ingestion
    worker concurrency to remain one; two processes each running their own
    limiter would double the effective rate.
    """

    def __init__(
        self,
        requests_per_second: float = SEC_REQUESTS_PER_SECOND,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._min_interval = 1.0 / requests_per_second
        self._sleep = sleep
        self._clock: Callable[[], float] = time.monotonic
        self._last_call: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._last_call is not None:
            remaining = self._min_interval - (now - self._last_call)
            if remaining > 0:
                self._sleep(remaining)
        self._last_call = now


class ResilientHttpClient:
    def __init__(
        self,
        client: httpx.Client,
        *,
        source_name: str,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        rate_limiter: SecRateLimiter | None = None,
        cache_root: Path | None = None,
        cache_ttl_seconds: int = 3600,
    ) -> None:
        self._client = client
        self._source_name = source_name
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep
        self._rate_limiter = rate_limiter
        self._immutable_cache: dict[str, HttpResult] = {}
        self._cache_root = cache_root
        self._cache_ttl_seconds = cache_ttl_seconds
        if self._cache_root is not None:
            self._cache_root.mkdir(parents=True, exist_ok=True)

    def get_json(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        record_id: str | None = None,
        cache: bool = False,
    ) -> HttpResult:
        cache_key = self._cache_key("GET", url, record_id=record_id)
        if cache:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached
        response = self._request_with_retries("GET", url, headers=headers)
        result = self._json_result(response, url, record_id=record_id)
        if cache:
            self._cache_put(cache_key, result)
        return result

    def get_bytes(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        allowed_content_types: tuple[str, ...] | None = None,
        record_id: str | None = None,
        immutable: bool = False,
        cache: bool = False,
    ) -> HttpResult:
        if immutable and url in self._immutable_cache:
            memory_cached = self._immutable_cache[url]
            return HttpResult(
                payload=memory_cached.payload,
                source=memory_cached.source,
                from_cache=True,
            )

        cache_key = self._cache_key("GET", url, record_id=record_id)
        if cache:
            cached = self._cache_get(cache_key)
            if cached is not None and isinstance(cached.payload, bytes):
                return cached

        response = self._request_with_retries("GET", url, headers=headers)
        content_type = response.headers.get("content-type", "")
        if allowed_content_types and not any(a in content_type for a in allowed_content_types):
            raise ContentTypeError(
                f"expected one of {allowed_content_types}, got {content_type!r} from {url}"
            )
        source = SourceRef.now(
            source_name=self._source_name,
            source_url=url,
            checksum=hashlib.sha256(response.content).hexdigest(),
            record_id=record_id,
        )
        self._write_immutable_raw(response.content, source.checksum or "")
        result = HttpResult(payload=response.content, source=source)
        if immutable:
            self._immutable_cache[url] = result
        if cache:
            self._cache_put(cache_key, result)
        return result

    def post_json(
        self,
        url: str,
        *,
        json: Any,
        idempotent: bool | None = None,
        headers: dict[str, str] | None = None,
        allowed_content_types: tuple[str, ...] = ("application/json",),
        cache: bool = False,
    ) -> HttpResult:
        if idempotent is None:
            raise IdempotencyRequiredError(
                f"post_json({url}) requires an explicit idempotent=True/False decision"
            )
        cache_key = self._cache_key("POST", url, body=json)
        if cache:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached
        if idempotent:
            response = self._request_with_retries("POST", url, headers=headers, json=json)
        else:
            response = self._dispatch("POST", url, headers=headers, json=json)
            response.raise_for_status()
        result = self._json_result(response, url, allowed_content_types=allowed_content_types)
        if cache:
            self._cache_put(cache_key, result)
        return result

    def is_cached(
        self,
        method: str,
        url: str,
        *,
        body: Any = None,
        record_id: str | None = None,
    ) -> bool:
        """Return whether a fresh response already exists for a request.

        This small read-only seam lets an adapter enforce a provider's live
        request budget without counting a replay from the local cache.
        """

        cache_key = self._cache_key(method, url, body=body, record_id=record_id)
        return self._cache_get(cache_key) is not None

    def _cache_key(
        self,
        method: str,
        url: str,
        *,
        body: Any = None,
        record_id: str | None = None,
    ) -> str:
        encoded = json.dumps(
            {"method": method, "url": url, "body": body, "record_id": record_id},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _cache_path(self, cache_key: str) -> Path | None:
        if self._cache_root is None:
            return None
        safe_source = "".join(
            character if character.isalnum() else "_" for character in self._source_name
        )
        return self._cache_root / safe_source / f"{cache_key}.json"

    def _cache_get(self, cache_key: str) -> HttpResult | None:
        path = self._cache_path(cache_key)
        if path is None or not path.exists():
            return None
        try:
            if time.time() - path.stat().st_mtime > self._cache_ttl_seconds:
                return None
            cached = json.loads(path.read_text(encoding="utf-8"))
            source_payload = cached["source"]
            source = SourceRef(
                source_name=str(source_payload["source_name"]),
                source_url=str(source_payload["source_url"]),
                retrieved_at=datetime.fromisoformat(str(source_payload["retrieved_at"])),
                checksum=source_payload.get("checksum"),
                record_id=source_payload.get("record_id"),
                field_path=source_payload.get("field_path"),
            )
            payload: Any = cached["payload"]
            if cached.get("payload_encoding") == "base64":
                payload = base64.b64decode(str(payload), validate=True)
            return HttpResult(payload=payload, source=source, from_cache=True)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def _cache_put(self, cache_key: str, result: HttpResult) -> None:
        path = self._cache_path(cache_key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: object = result.payload
        payload_encoding: str | None = None
        if isinstance(payload, bytes):
            payload = base64.b64encode(payload).decode("ascii")
            payload_encoding = "base64"
        cache_payload: dict[str, object] = {
            "payload": payload,
            "source": {
                "source_name": result.source.source_name,
                "source_url": result.source.source_url,
                "retrieved_at": result.source.retrieved_at.astimezone(UTC).isoformat(),
                "checksum": result.source.checksum,
                "record_id": result.source.record_id,
                "field_path": result.source.field_path,
            },
        }
        if payload_encoding is not None:
            cache_payload["payload_encoding"] = payload_encoding
        path.write_text(json.dumps(cache_payload, separators=(",", ":")), encoding="utf-8")

    def _json_result(
        self,
        response: httpx.Response,
        url: str,
        *,
        record_id: str | None = None,
        allowed_content_types: tuple[str, ...] = ("application/json",),
    ) -> HttpResult:
        content_type = response.headers.get("content-type", "")
        if not any(expected in content_type for expected in allowed_content_types):
            raise ContentTypeError(
                f"expected one of {allowed_content_types}, got {content_type!r} from {url}"
            )
        checksum = hashlib.sha256(response.content).hexdigest()
        source = SourceRef.now(
            source_name=self._source_name,
            source_url=url,
            checksum=checksum,
            record_id=record_id,
        )
        self._write_immutable_raw(response.content, checksum)
        return HttpResult(payload=response.json(), source=source)

    def _write_immutable_raw(self, content: bytes, checksum: str) -> None:
        """Retain a content-addressed copy of every fetched payload.

        The request-keyed JSON cache is intentionally a replaceable freshness
        index. This second path is immutable: a changed upstream response gets
        a new checksum path, so an old raw payload remains available for audit.
        """

        if self._cache_root is None:
            return
        safe_source = "".join(
            character if character.isalnum() else "_" for character in self._source_name
        )
        path = self._cache_root / safe_source / "raw" / f"{checksum}.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as handle:
                handle.write(content)
        except FileExistsError:
            # Content-addressing makes this the expected idempotent replay.
            return

    def _dispatch(
        self, method: str, url: str, *, headers: dict[str, str] | None, json: Any = None
    ) -> httpx.Response:
        if self._rate_limiter is not None:
            self._rate_limiter.wait()
        return self._client.request(method, url, headers=headers, json=json)

    def _request_with_retries(
        self, method: str, url: str, *, headers: dict[str, str] | None = None, json: Any = None
    ) -> httpx.Response:
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self._dispatch(method, url, headers=headers, json=json)
            except httpx.TimeoutException:
                if attempt > self._max_retries:
                    msg = f"timed out after {attempt} attempts: {url}"
                    raise RetriesExhaustedError(msg) from None
                self._sleep(self._backoff_seconds * attempt)
                continue

            if response.status_code == 429:
                if attempt > self._max_retries:
                    raise RetriesExhaustedError(f"rate limited after {attempt} attempts: {url}")
                retry_after = response.headers.get("retry-after")
                delay = float(retry_after) if retry_after else self._backoff_seconds * attempt
                self._sleep(delay)
                continue

            if response.status_code >= 500:
                if attempt > self._max_retries:
                    raise RetriesExhaustedError(
                        f"server error {response.status_code} after {attempt} attempts: {url}"
                    )
                self._sleep(self._backoff_seconds * attempt)
                continue

            response.raise_for_status()
            return response
