"""HTTP client for the instructor market API.

Retry policy (from the lab contract):

* 429, 503 and transport errors are transient: retry the *same* body, honour ``Retry-After``,
  and never sleep past the deadline (server time is authoritative).
* 401, 403, 409, 422 and every other status are final: report them, do not retry.

The bearer token is only ever placed in the request header. It is scrubbed from any error text.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Protocol

import requests

RETRYABLE_STATUS = frozenset({429, 503})
BACKOFF_BASE_SECONDS = 0.5
BACKOFF_CAP_SECONDS = 8.0
RETRY_AFTER_CAP_SECONDS = 30.0
DEFAULT_TIMEOUT_SECONDS = 5.0

GAVE_UP_DEADLINE = "deadline"
GAVE_UP_FINAL_STATUS = "final_status"
GAVE_UP_EXHAUSTED = "exhausted"


class Transport(Protocol):
    def request(self, method: str, url: str, *, headers: dict[str, str],
                data: str | None, params: dict[str, Any] | None,
                timeout: float) -> Any: ...


class _RequestsTransport:
    def __init__(self) -> None:
        self._session = requests.Session()

    def request(self, method: str, url: str, *, headers: dict[str, str],
                data: str | None, params: dict[str, Any] | None, timeout: float) -> Any:
        body = data.encode("utf-8") if data is not None else None
        return self._session.request(method, url, headers=headers, data=body, params=params,
                                     timeout=timeout)


def parse_utc(value: str) -> datetime:
    """Parse an RFC 3339 UTC timestamp such as 2026-12-05T10:01:30Z."""
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


@dataclass
class SendResult:
    ok: bool
    status: int | None = None
    body: dict[str, Any] | None = None
    error: str | None = None
    attempts: int = 0
    gave_up: str | None = None
    log: list[dict[str, Any]] = field(default_factory=list)


OnAttempt = Callable[[int, int | None, dict[str, Any] | None, str | None], None]


class MarketClient:
    def __init__(self, base_url: str, token: str, *, transport: Transport | None = None,
                 clock: Callable[[], datetime] | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token
        self._transport = transport or _RequestsTransport()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep
        self._timeout = timeout
        self._skew = timedelta(0)  # server time minus local time, learned from Date headers

    # ---- time ------------------------------------------------------------------------
    def server_now(self) -> datetime:
        return self._clock() + self._skew

    def _learn_skew(self, response: Any) -> None:
        raw = getattr(response, "headers", {}).get("Date")
        if not raw:
            return
        try:
            self._skew = parsedate_to_datetime(raw).astimezone(timezone.utc) - self._clock()
        except (TypeError, ValueError):
            return

    # ---- helpers ---------------------------------------------------------------------
    def _scrub(self, text: str) -> str:
        return text.replace(self._token, "***") if self._token else text

    def _headers(self, has_body: bool) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}
        if has_body:
            headers["Content-Type"] = "application/json"
        return headers

    @staticmethod
    def _json(response: Any) -> dict[str, Any] | None:
        try:
            value = response.json()
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def _retry_after(response: Any) -> float | None:
        raw = getattr(response, "headers", {}).get("Retry-After")
        if raw is None:
            return None
        try:
            return max(0.0, float(raw))
        except ValueError:
            try:
                return max(0.0, (parsedate_to_datetime(raw) - datetime.now(timezone.utc))
                           .total_seconds())
            except (TypeError, ValueError):
                return None

    def _wait_for(self, attempt: int, retry_after: float | None, *, bounded: bool) -> float:
        """Honour Retry-After in full. Only without a deadline is it capped, so we never hang."""
        if retry_after is not None:
            return retry_after if bounded else min(retry_after, RETRY_AFTER_CAP_SECONDS)
        return min(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), BACKOFF_CAP_SECONDS)

    # ---- core ------------------------------------------------------------------------
    def send(self, method: str, path: str, *, body: str | None = None,
             params: dict[str, Any] | None = None, deadline: datetime | None = None,
             max_attempts: int = 8, on_attempt: OnAttempt | None = None) -> SendResult:
        """Send one request, retrying transient failures with the identical body."""
        url = f"{self.base_url}{path}"
        result = SendResult(ok=False)
        for attempt in range(1, max_attempts + 1):
            result.attempts = attempt
            status: int | None = None
            parsed: dict[str, Any] | None = None
            error: str | None = None
            retry_after: float | None = None
            try:
                response = self._transport.request(
                    method, url, headers=self._headers(body is not None), data=body,
                    params=params, timeout=self._timeout)
                self._learn_skew(response)
                status = int(response.status_code)
                parsed = self._json(response)
                retry_after = self._retry_after(response)
                if not 200 <= status < 300:
                    error = f"HTTP {status}"
                    if parsed and parsed.get("error_code"):
                        error += f" {parsed['error_code']}"
            except (requests.RequestException, OSError, TimeoutError) as exc:
                error = self._scrub(f"{type(exc).__name__}: {exc}")
            result.status, result.body, result.error = status, parsed, error
            result.log.append({"attempt": attempt, "status": status, "error": error})
            if on_attempt is not None:
                on_attempt(attempt, status, parsed, error)

            if status is not None and 200 <= status < 300:
                result.ok, result.error = True, None
                return result
            transient = status is None or status in RETRYABLE_STATUS
            if not transient:
                result.gave_up = GAVE_UP_FINAL_STATUS
                return result
            if attempt == max_attempts:
                result.gave_up = GAVE_UP_EXHAUSTED
                return result
            wait = self._wait_for(attempt, retry_after, bounded=deadline is not None)
            if deadline is not None and self.server_now() + timedelta(seconds=wait) >= deadline:
                result.gave_up = GAVE_UP_DEADLINE
                return result
            self._sleep(wait)
        return result  # pragma: no cover

    # ---- endpoints -------------------------------------------------------------------
    def get_session(self) -> SendResult:
        return self.send("GET", "/v1/session", max_attempts=1)

    def get_bars(self, limit: int) -> SendResult:
        return self.send("GET", "/v1/bars", params={"limit": limit}, max_attempts=1)

    def post_prediction(self, payload_json: str, *, deadline: datetime | None,
                        on_attempt: OnAttempt | None = None) -> SendResult:
        return self.send("POST", "/v1/predictions", body=payload_json, deadline=deadline,
                         on_attempt=on_attempt)

    def post_evidence(self, payload_json: str, *, deadline: datetime | None,
                      max_attempts: int = 1) -> SendResult:
        return self.send("POST", "/v1/agent-events", body=payload_json, deadline=deadline,
                         max_attempts=max_attempts)
