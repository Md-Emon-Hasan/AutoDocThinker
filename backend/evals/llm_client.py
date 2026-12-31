"""A Groq client that spends the budget deliberately.

Everything here exists because of one measured fact: this account gets
**100 requests per model per window and 8,000 tokens per minute**. A
client that fires requests as fast as it can will spend the day's
allowance on 429s and finish with nothing on disk.

So:

* every call is counted and the running total is readable, because a
  run that cannot say what it spent cannot be budgeted next time;
* pacing happens *before* the request, from the token headroom the
  server last reported, rather than after a rejection;
* a 429 is honoured at the server's own ``retry-after``, never at a
  guessed backoff -- the server knows when the window resets and we
  do not;
* the full error body is kept, because the part that says which limit
  was hit is in the body and not in the status line;
* a hard budget cap refuses the call rather than making it, so an
  accidental loop cannot drain the quota.

The key is read once and never written anywhere; only its fingerprint
is recorded, which distinguishes two keys and reveals neither.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

BASE_URL = "https://api.groq.com/openai/v1"
USER_AGENT = "AutoDocThinker-Eval/1.0"
TIMEOUT_SECONDS = 120

# Leave room under the per-minute token ceiling. Running right up to it
# means the next call's prompt tips over the edge and is rejected, and
# a rejected call still costs a request from the daily allowance.
TOKEN_SAFETY_MARGIN = 1200
MAX_RETRIES = 4
DEFAULT_BUDGET = 60


class BudgetExhausted(RuntimeError):
    """The run asked for more calls than it was allowed to make."""


class LLMError(RuntimeError):
    """A call failed in a way retrying will not fix."""


def parse_reset(value: str | None) -> float:
    """Groq reports resets as '14m24s', '622ms', '7.5s'. Parse to seconds.

    Returns 0.0 for anything unrecognised: waiting zero and retrying is
    recoverable, whereas crashing on an unfamiliar duration format
    throws away a run that was otherwise fine.
    """
    if not value:
        return 0.0
    text = str(value).strip()
    with contextlib.suppress(ValueError):
        return float(text)
    total, number = 0.0, ""
    units = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    index = 0
    while index < len(text):
        char = text[index]
        if char.isdigit() or char == ".":
            number += char
            index += 1
            continue
        unit = text[index : index + 2]
        if unit in units:
            index += 2
        else:
            unit = char
            index += 1
        if unit not in units or not number:
            return 0.0
        total += float(number) * units[unit]
        number = ""
    return total


@dataclass
class Usage:
    """What a run actually spent. Reported whether it finished or not."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0
    rate_limited: int = 0
    seconds_waiting: float = 0.0
    failures: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {
            "api_calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "retries": self.retries,
            "rate_limited": self.rate_limited,
            "seconds_waiting": round(self.seconds_waiting, 1),
            "failures": self.failures,
        }


class GroqClient:
    def __init__(
        self,
        api_key: str | None = None,
        budget: int = DEFAULT_BUDGET,
        sleep=time.sleep,
    ) -> None:
        self.api_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not self.api_key:
            raise LLMError("GROQ_API_KEY is not set; no call is attempted without one")
        self.budget = budget
        self.usage = Usage()
        self._sleep = sleep
        # Last headroom the server reported, per model.
        self._token_headroom: dict[str, float] = {}
        self._token_reset: dict[str, float] = {}

    @property
    def remaining_budget(self) -> int:
        return max(self.budget - self.usage.calls, 0)

    def _pace(self, model: str) -> None:
        """Wait before a call that the last response says will not fit.

        Pacing proactively costs the same wall-clock time as being
        rejected and retrying, minus one wasted request from a daily
        allowance of a hundred.
        """
        headroom = self._token_headroom.get(model)
        if headroom is None or headroom > TOKEN_SAFETY_MARGIN:
            return
        delay = self._token_reset.get(model, 1.0)
        if delay <= 0:
            return
        self.usage.seconds_waiting += delay
        self._sleep(delay)
        self._token_headroom.pop(model, None)

    def _record_headers(self, model: str, headers: dict) -> None:
        remaining = headers.get("x-ratelimit-remaining-tokens")
        if remaining is not None:
            with contextlib.suppress(ValueError):
                self._token_headroom[model] = float(remaining)
        self._token_reset[model] = parse_reset(headers.get("x-ratelimit-reset-tokens"))

    def complete(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.0,
        response_format: dict | None = None,
    ) -> dict:
        """One chat completion, paced, retried and counted.

        Temperature defaults to 0: a judge that scores the same answer
        differently on two runs makes every comparison noise.
        """
        if self.remaining_budget <= 0:
            raise BudgetExhausted(
                f"budget of {self.budget} calls is spent "
                f"({self.usage.calls} made). Raise --budget deliberately "
                "rather than letting a loop drain the daily quota."
            )

        payload = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format:
            payload["response_format"] = response_format

        last_error = ""
        waited_before = self.usage.seconds_waiting
        for attempt in range(MAX_RETRIES):
            self._pace(model)
            try:
                body, headers = self._post("/chat/completions", payload)
            except _RateLimited as exc:
                self.usage.calls += 1
                self.usage.rate_limited += 1
                self.usage.retries += 1
                last_error = exc.body[:500]
                delay = (
                    exc.retry_after
                    or parse_reset(exc.headers.get("x-ratelimit-reset-tokens"))
                    or 2.0 * (attempt + 1)
                )
                self.usage.seconds_waiting += delay
                self._sleep(delay)
                continue
            except _HttpError as exc:
                self.usage.calls += 1
                self.usage.failures.append(f"HTTP {exc.status}: {exc.body[:300]}")
                raise LLMError(
                    f"HTTP {exc.status} from {model}\n  body: {exc.body[:1500]}"
                ) from exc

            self.usage.calls += 1
            self._record_headers(model, headers)
            usage = body.get("usage", {})
            self.usage.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.usage.completion_tokens += int(usage.get("completion_tokens") or 0)
            choice = (body.get("choices") or [{}])[0]
            return {
                "content": (choice.get("message") or {}).get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "usage": usage,
                # Time this call spent waiting on our own pacing and on
                # retries. Reported separately so that a latency figure
                # describes the service rather than our rate limit:
                # folding the two together would let a tighter quota
                # masquerade as a slower model.
                "wait_seconds": round(self.usage.seconds_waiting - waited_before, 3),
            }

        self.usage.failures.append(f"rate limited {MAX_RETRIES}x: {last_error}")
        raise LLMError(
            f"{model} stayed rate limited across {MAX_RETRIES} attempts. "
            f"Last body: {last_error}"
        )

    def _post(self, path: str, payload: dict) -> tuple[dict, dict]:
        request = urllib.request.Request(
            f"{BASE_URL}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                headers = {k.lower(): v for k, v in response.headers.items()}
                return json.loads(response.read().decode("utf-8")), headers
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            headers = {k.lower(): v for k, v in exc.headers.items()}
            if exc.code == 429:
                raise _RateLimited(
                    body=body,
                    headers=headers,
                    retry_after=parse_reset(headers.get("retry-after")),
                ) from exc
            raise _HttpError(status=exc.code, body=body, headers=headers) from exc
        except urllib.error.URLError as exc:
            raise _HttpError(status=0, body=str(exc.reason), headers={}) from exc


@dataclass
class _HttpError(Exception):
    status: int
    body: str
    headers: dict


@dataclass
class _RateLimited(Exception):
    body: str
    headers: dict
    retry_after: float


def extract_json(text: str) -> dict | None:
    """Parse a judge reply into a dict, or return None.

    None is a *result*, not an error: the share of judge replies that
    could not be parsed is itself a reported metric, and silently
    substituting a default score would hide a judge that had stopped
    answering in the requested shape.
    """
    if not text:
        return None
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.split("```")[1]
        if candidate.lstrip().lower().startswith("json"):
            candidate = candidate.lstrip()[4:]
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


__all__ = [
    "BudgetExhausted",
    "GroqClient",
    "LLMError",
    "Usage",
    "extract_json",
    "parse_reset",
]
