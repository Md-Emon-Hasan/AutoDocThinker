"""Check the key, the model ids and the budget BEFORE spending calls.

    python -m evals.groq_preflight

Three things go wrong often enough to be worth one cheap request:

* the key is missing, revoked, or belongs to a different account;
* the model id in the config no longer exists, which fails only once
  the run is already underway and half the budget is gone;
* the remaining quota is smaller than the run needs, which is cheaper
  to discover now than at case 47 of 60.

Quotas on Groq are per-organization and per-day as well as
per-minute, so swapping in another key from the same account changes
nothing -- the headers below report what is actually left, rather than
what a pricing page says should be.

The key itself is never printed, logged or written to disk; only a
short fingerprint, which is enough to tell two keys apart and useless
to anyone who reads it.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

from evals.checkpoint import key_fingerprint

BASE_URL = "https://api.groq.com/openai/v1"
TIMEOUT_SECONDS = 30

# urllib's default User-Agent is blocked at the edge (HTTP 403, Cloudflare
# "error code: 1010"), which looks exactly like a bad key and sends you
# rotating credentials that were fine all along. A plain client name is
# enough; it deliberately carries no contact details.
USER_AGENT = "AutoDocThinker-Eval/1.0"

# Rate-limit facts the server reports. Read from the response rather
# than assumed, because the published free-tier numbers are secondary
# sources and differ per model and per account.
RATE_LIMIT_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "retry-after",
)


class PreflightError(RuntimeError):
    pass


def api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise PreflightError(
            "GROQ_API_KEY is not set. Export it, or put it in .env and load "
            "that before running; no call is attempted without one."
        )
    return key


def _request(path: str, key: str, payload: dict | None = None) -> tuple[dict, dict]:
    """One request, returning (body, headers). Errors carry their body.

    The full error body is returned rather than just the status line,
    because the useful part -- which limit was hit, when it resets, the
    exact model id that was rejected -- is in the body, and an
    exception message alone sends you guessing.
    """
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
        method="POST" if data else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            headers = {k.lower(): v for k, v in response.headers.items()}
            return json.loads(response.read().decode("utf-8")), headers
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        headers = {k.lower(): v for k, v in exc.headers.items()}
        raise PreflightError(
            f"HTTP {exc.code} from {path}\n"
            f"  body: {body[:2000]}\n"
            f"  rate limit headers: {rate_limits(headers) or 'none reported'}"
        ) from exc
    except urllib.error.URLError as exc:
        raise PreflightError(f"could not reach {BASE_URL}{path}: {exc.reason}") from exc


def rate_limits(headers: dict) -> dict:
    return {k: headers[k] for k in RATE_LIMIT_HEADERS if k in headers}


def list_models(key: str) -> list[dict]:
    body, _ = _request("/models", key)
    return sorted(body.get("data", []), key=lambda m: m.get("id", ""))


def probe_model(key: str, model: str) -> dict:
    """One minimal completion, to learn this model's actual limits.

    A model listed by /models can still refuse a completion -- it may
    be deprecated, gated, or unavailable to this account -- and the
    rate-limit headers only come back on a real completion request.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
        "max_completion_tokens": 5,
        "temperature": 0.0,
    }
    body, headers = _request("/chat/completions", key, payload)
    usage = body.get("usage", {})
    return {
        "model": model,
        "reply": (body.get("choices") or [{}])[0]
        .get("message", {})
        .get("content", "")
        .strip(),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "limits": rate_limits(headers),
    }


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        key = api_key()
    except PreflightError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"key fingerprint: {key_fingerprint(key)}")
    try:
        models = list_models(key)
    except PreflightError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"\n{len(models)} model(s) available:")
    for model in models:
        print(
            f"  {model.get('id'):<45} ctx={model.get('context_window')!s:>7} "
            f"owner={model.get('owned_by')}"
        )

    for model in argv:
        print(f"\nprobing {model} ...")
        try:
            result = probe_model(key, model)
        except PreflightError as exc:
            print(f"  REFUSED: {exc}")
            continue
        print(f"  reply={result['reply']!r} tokens={result['prompt_tokens']}")
        for name, value in result["limits"].items():
            print(f"  {name}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
