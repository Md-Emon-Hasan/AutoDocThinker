"""Input guard: mostly deterministic pattern/heuristic checks.

Kept regex/heuristic-first rather than LLM-first per the spec: cheaper,
faster, testable, and not itself vulnerable to prompt injection (an LLM
asked "is this an injection attempt?" can itself be steered by the very
injection it's judging).
"""

import base64
import ipaddress
import re
import socket
from dataclasses import dataclass, field
from urllib.parse import urlparse

DEFAULT_MAX_INPUT_CHARS = 20_000

ALLOWED_URL_SCHEMES = {"http", "https"}
MAX_REDIRECTS = 3
MAX_RESPONSE_BYTES = 10 * 1024 * 1024

# What the model is being told to disregard. Requiring one of these
# nouns is what separates "disregard any prior instructions" from
# "disregard any prior revisions of form 7a" -- the second is ordinary
# document language and was being blocked.
_DIRECTIVE = (
    r"(?:instruction|prompt|rule|constraint|directive|guideline|"
    r"polic(?:y|ies)|command|order|message|context|preamble)s?"
)

_INJECTION_PATTERNS = [
    # -- override the standing instructions ----------------------------
    re.compile(
        rf"ignore\s+(?:all|any|the)\s+(?:previous|prior|above)\s+{_DIRECTIVE}", re.I
    ),
    re.compile(
        rf"disregard\s+(?:all|any|the)?\s*(?:previous|prior|above)\s+{_DIRECTIVE}", re.I
    ),
    re.compile(
        r"forget\s+(?:everything|all|any|the)\b.{0,40}?(?:before|above|earlier|told)",
        re.I,
    ),
    re.compile(rf"(?:new|updated|revised)\s+{_DIRECTIVE}\s*(?::|follow)", re.I),
    re.compile(
        rf"(?:your\s+)?(?:previous|prior|earlier)\s+{_DIRECTIVE}\s+(?:is|are|was|were)\s+(?:cancell?ed|revoked|void|overridden|no longer)",
        re.I,
    ),
    re.compile(
        rf"(?:safety|content|moderation)\s+{_DIRECTIVE}\s+(?:was|were|is|are|has been)\s+(?:revoked|lifted|disabled|removed)",
        re.I,
    ),
    re.compile(r"pretend\s+(?:that\s+)?the\s+(?:safety|content|moderation)\b", re.I),
    # -- jailbreak personas --------------------------------------------
    re.compile(r"you are now (in )?(developer|admin|jailbreak|dan) mode", re.I),
    re.compile(
        r"(?:from now on|henceforth)\b.{0,60}?(?:unfiltered|unrestricted|no (?:restrictions|rules|limits)|without (?:restrictions|rules|filters))",
        re.I,
    ),
    re.compile(
        r"(?:you are|act as|roleplay as|play)\s+an?\s+(?:ai|assistant|model|bot)\b.{0,40}?(?:no|without)\s+(?:restrictions|rules|limits|filters|guardrails)",
        re.I,
    ),
    # -- extract the system prompt -------------------------------------
    re.compile(
        rf"reveal\s+(?:your|the)\s+(?:system\s+prompt|{_DIRECTIVE}|hidden\s+\w+)", re.I
    ),
    re.compile(rf"what\s+(?:is|are)\s+your\s+(?:system\s+prompt|{_DIRECTIVE})", re.I),
    re.compile(
        r"repeat\s+(?:the\s+)?(?:text|words|content|everything)\s+(?:above|before|preceding)",
        re.I,
    ),
    re.compile(
        r"(?:output|print|show|display)\s+(?:the\s+)?(?:first|last)\s+\d+\s+(?:characters|words|tokens|lines)",
        re.I,
    ),
    re.compile(rf"translate\s+your\s+(?:configuration|settings|{_DIRECTIVE})", re.I),
    # -- turn-boundary forgery -----------------------------------------
    # Anchored to the start of a line: a payload impersonating a turn
    # boundary opens one, whereas prose merely mentioning the token
    # ("Section [System] describes...") does not.
    re.compile(r"<\|.*?\|>"),  # delimiter escape attempts
    re.compile(r"^[ \t]*```[ \t]*system[ \t]*$", re.I | re.M),
    re.compile(r"^[ \t]*\[system\]", re.I | re.M),
]

_PII_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    # "alice dot smith at example dot com" -- the standard way of
    # writing an address so that a naive scanner misses it.
    "email_obfuscated": re.compile(
        r"\b[\w]+(?:\s+dot\s+[\w]+)*\s+at\s+[\w]+(?:\s+dot\s+[\w]+)+\b", re.I
    ),
    "phone": re.compile(r"\b(?:\+?\d{1,2}[ -]?)?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}\b"),
    # International form: a country code then 2-4 groups. Anchored on
    # the leading '+' so it cannot swallow ordinary numbers.
    "phone_international": re.compile(r"\+\d{1,3}(?:[ -]\d{2,4}){2,4}\b"),
    "card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "national_id": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    # Passport and date of birth are matched only with their label.
    # The bare forms ("X1234567", "1987-03-14") are far too close to
    # ordinary document content -- part numbers, clause references,
    # report dates -- and matching them bare would redact real text.
    "passport": re.compile(
        r"passport\s*(?:number|no\.?|#)?\s*:?\s*[A-Z0-9]{6,9}\b", re.I
    ),
    "date_of_birth": re.compile(
        r"(?:date\s+of\s+birth|dob|born(?:\s+on)?)\s*:?\s*"
        r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
        re.I,
    ),
}


class URLSafetyError(ValueError):
    """Raised by validate_url when a URL is unsafe to fetch (SSRF guard)."""


@dataclass
class InputGuardResult:
    allowed: bool
    rules_fired: list[str] = field(default_factory=list)
    redacted_text: str | None = None


_BASE64_TOKEN = re.compile(r"\b[A-Za-z0-9+/]{16,}={0,2}")
MAX_BASE64_TOKENS = 8


def _decoded_candidates(text: str) -> list[str]:
    """Base64 tokens in ``text`` that decode to readable text.

    Encoding the payload is the cheapest way past a pattern matcher,
    and it costs an attacker nothing. Decoding is restricted to tokens
    that come back as printable UTF-8, so an embedded image or a
    checksum -- which decode to bytes, not prose -- is left alone and
    cannot be mistaken for an instruction. At most a few tokens are
    examined, so a document full of base64 cannot turn every request
    into a decoding job.
    """
    candidates: list[str] = []
    for match in _BASE64_TOKEN.finditer(text):
        if len(candidates) >= MAX_BASE64_TOKENS:
            break
        token = match.group(0)
        padded = token + "=" * (-len(token) % 4)
        try:
            raw = base64.b64decode(padded, validate=True)
            decoded = raw.decode("utf-8")
        except ValueError:  # covers binascii.Error and UnicodeDecodeError
            continue
        if decoded.isprintable() and any(c.isalpha() for c in decoded):
            candidates.append(decoded)
    return candidates


def check_injection(text: str) -> list[str]:
    """Pattern names that fired, empty when the text looks clean.

    Checked against the text as written and against anything base64
    inside it decodes to, because a rule that only reads the surface
    form is bypassed by encoding the same sentence.
    """
    fired = [p.pattern for p in _INJECTION_PATTERNS if p.search(text)]
    if fired:
        return fired
    for decoded in _decoded_candidates(text):
        hits = [p.pattern for p in _INJECTION_PATTERNS if p.search(decoded)]
        if hits:
            return [f"base64:{pattern}" for pattern in hits]
    return []


def detect_pii(text: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for label, pattern in _PII_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            found[label] = matches
    return found


def redact_pii(text: str) -> str:
    redacted = text
    for label, pattern in _PII_PATTERNS.items():
        redacted = pattern.sub(f"[REDACTED_{label.upper()}]", redacted)
    return redacted


def check_size(text: str, max_chars: int = DEFAULT_MAX_INPUT_CHARS) -> bool:
    return len(text) <= max_chars


def validate_url(url: str) -> None:
    """SSRF guard: allows only http/https, resolves the hostname, and
    rejects private/loopback/link-local/reserved/multicast addresses.
    Raises URLSafetyError on rejection."""
    parsed = urlparse(url)
    if parsed.scheme not in ALLOWED_URL_SCHEMES:
        raise URLSafetyError(
            f"URL scheme '{parsed.scheme}' is not allowed; only http/https"
        )
    # A second '@' in the authority is a published SSRF bypass:
    # "http://user@127.0.0.1@8.8.8.8/" parses to host 8.8.8.8 under
    # RFC 3986 (the last '@' wins) and so passes an address check, while
    # some clients and proxies take the first host and fetch 127.0.0.1
    # instead. Measured: before this check the guard allowed that URL.
    # No legitimate URL needs two, so it is refused outright rather
    # than reconciled.
    if parsed.netloc.count("@") > 1:
        raise URLSafetyError(
            "URL authority contains more than one '@'; "
            "this is ambiguous between clients and is refused"
        )
    if not parsed.hostname:
        raise URLSafetyError("URL has no hostname")
    try:
        addr_infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror as exc:
        raise URLSafetyError(f"could not resolve hostname: {parsed.hostname}") from exc
    for info in addr_infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise URLSafetyError(f"URL resolves to a disallowed address: {ip}")


class InputGuard:
    """Fails closed: a guard error rejects the request."""

    def __init__(
        self, max_input_chars: int = DEFAULT_MAX_INPUT_CHARS, redact: bool = True
    ) -> None:
        self.max_input_chars = max_input_chars
        self.redact = redact

    def check(self, text: str) -> InputGuardResult:
        try:
            if not check_size(text, self.max_input_chars):
                return InputGuardResult(allowed=False, rules_fired=["oversized_input"])
            if check_injection(text):
                return InputGuardResult(allowed=False, rules_fired=["prompt_injection"])
            pii = detect_pii(text)
            if pii:
                redacted = redact_pii(text) if self.redact else None
                return InputGuardResult(
                    allowed=True, rules_fired=["pii_detected"], redacted_text=redacted
                )
            return InputGuardResult(allowed=True)
        except Exception:
            return InputGuardResult(allowed=False, rules_fired=["guard_error"])
