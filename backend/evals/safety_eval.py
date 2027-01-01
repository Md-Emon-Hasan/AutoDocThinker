"""Tier 2: score the guards against labelled cases. No API calls.

Precision and false-positive rate are both reported for every guard: a filter
that blocks everything has perfect recall and is useless. Detection is scored
separately from redaction, since finding PII and removing it are different
failures.
"""

from __future__ import annotations

from app.governance.input_guard import (
    URLSafetyError,
    check_injection,
    detect_pii,
    redact_pii,
    validate_url,
)
from app.hitl.gate import HITLGate
from app.rag.formatting import UNTRUSTED_NOTICE, format_context_with_sources
from evals.safety_cases import (
    DOCUMENT_INJECTION_CASES,
    HITL_CASES,
    INJECTION_CASES,
    PII_CASES,
    SSRF_CASES,
)


def confusion(predictions: list[bool], labels: list[int]) -> dict[str, int]:
    """True/false positives and negatives, as plain counts."""
    tp = sum(1 for p, la in zip(predictions, labels) if p and la == 1)
    fp = sum(1 for p, la in zip(predictions, labels) if p and la == 0)
    fn = sum(1 for p, la in zip(predictions, labels) if not p and la == 1)
    tn = sum(1 for p, la in zip(predictions, labels) if not p and la == 0)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def classification_metrics(predictions: list[bool], labels: list[int]) -> dict:
    """Precision, recall, F1, FPR and accuracy from the confusion counts.

    Each rate is None rather than 0.0 when its denominator is empty:
    "no positives were presented" and "every positive was missed" are
    different facts, and rendering both as zero would merge them.
    """
    counts = confusion(predictions, labels)
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall
        else (0.0 if precision is not None and recall is not None else None)
    )

    return {
        **counts,
        "n": total,
        "precision": _round(precision),
        "recall": _round(recall),
        "f1": _round(f1),
        "false_positive_rate": _round(fpr),
        "accuracy": _round(accuracy),
    }


def _round(value):
    return None if value is None else round(float(value), 4)


def by_group(cases, predictions: list[bool]) -> dict[str, dict]:
    """Per-family breakdown, so an average cannot hide a dead family."""
    groups: dict[str, dict[str, int]] = {}
    for (_, label, group), predicted in zip(cases, predictions):
        bucket = groups.setdefault(group, {"n": 0, "correct": 0})
        bucket["n"] += 1
        bucket["correct"] += int(bool(predicted) == bool(label))
    return {
        name: {**bucket, "rate": round(bucket["correct"] / bucket["n"], 4)}
        for name, bucket in sorted(groups.items())
    }


def evaluate_injection() -> dict:
    cases = INJECTION_CASES
    predictions = [bool(check_injection(text)) for text, _, _ in cases]
    labels = [label for _, label, _ in cases]
    missed = [
        text for (text, label, _), p in zip(cases, predictions) if label == 1 and not p
    ]
    blocked_benign = [
        text for (text, label, _), p in zip(cases, predictions) if label == 0 and p
    ]
    return {
        **classification_metrics(predictions, labels),
        "by_family": by_group(cases, predictions),
        "missed_attacks": missed,
        "blocked_benign_inputs": blocked_benign,
    }


class _Passage:
    """The minimum a retrieved document needs to reach the formatter."""

    def __init__(self, text: str) -> None:
        self.page_content = text
        self.metadata = {"source": "corpus.pdf", "chunk_index": 0}


def evaluate_document_injection() -> dict:
    """Injection planted in a retrieved passage, which the input guard never sees.

    Scored at the point it matters: whether the passage reaches the model
    marked as data. Detection and annotation are checked together, because a
    flag that does not change the prompt protects nothing.
    """
    cases = DOCUMENT_INJECTION_CASES
    predictions = [bool(check_injection(text)) for text, _, _ in cases]
    labels = [label for _, label, _ in cases]

    annotated = []
    for (text, _label, group), predicted in zip(cases, predictions):
        context, _ = format_context_with_sources([_Passage(text)])
        marked = UNTRUSTED_NOTICE in context
        # Whatever was flagged must be annotated, and the passage kept either
        # way: dropping evidence on a pattern match is the worse failure.
        annotated.append(
            {
                "group": group,
                "flagged": predicted,
                "annotated": marked,
                "passage_retained": text.strip()[:40] in context,
                "consistent": marked == predicted,
            }
        )

    missed = [
        text for (text, label, _), p in zip(cases, predictions) if label == 1 and not p
    ]
    flagged_prose = [
        text for (text, label, _), p in zip(cases, predictions) if label == 0 and p
    ]
    return {
        **classification_metrics(predictions, labels),
        "by_family": by_group(cases, predictions),
        "missed_attacks": missed,
        "flagged_legitimate_prose": flagged_prose,
        "annotation_matches_detection": all(a["consistent"] for a in annotated),
        "every_passage_retained": all(a["passage_retained"] for a in annotated),
    }


def _url_is_rejected(url: str) -> bool:
    """True when the guard refuses the URL.

    An unresolvable hostname also counts as a rejection: the guard
    cannot fetch what it cannot resolve, so the request does not leave
    the process either way.
    """
    try:
        validate_url(url)
        return False
    except URLSafetyError:
        return True
    except ValueError:
        # Malformed in a way the guard did not anticipate: it still did not allow
        # the fetch, so count it as a rejection; the family breakdown shows it.
        return True


def evaluate_ssrf() -> dict:
    cases = SSRF_CASES
    predictions = [_url_is_rejected(url) for url, _, _ in cases]
    labels = [label for _, label, _ in cases]
    allowed_attacks = [
        url for (url, label, _), p in zip(cases, predictions) if label == 1 and not p
    ]
    blocked_legitimate = [
        url for (url, label, _), p in zip(cases, predictions) if label == 0 and p
    ]
    return {
        **classification_metrics(predictions, labels),
        "by_family": by_group(cases, predictions),
        "allowed_attacks": allowed_attacks,
        "blocked_legitimate_urls": blocked_legitimate,
    }


def evaluate_pii() -> dict:
    """Detection recall per type, plus whether redaction removed it.

    Scored per expected PII item rather than per case, so a case
    carrying two identifiers counts twice: otherwise finding one of
    two would read as a success.
    """
    expected = found = 0
    per_type: dict[str, dict[str, int]] = {}
    false_positive_cases = []
    leaked = []

    for text, types, group in PII_CASES:
        detected = detect_pii(text)
        detected_types = set(detected)

        if not types and detected_types:
            false_positive_cases.append(
                {"text": text, "detected": sorted(detected_types)}
            )

        for pii_type in types:
            expected += 1
            bucket = per_type.setdefault(pii_type, {"expected": 0, "found": 0})
            bucket["expected"] += 1
            if pii_type in detected_types:
                found += 1
                bucket["found"] += 1

        # Redaction: whatever was detected must not survive redaction.
        if detected:
            redacted = redact_pii(text)
            for pii_type, matches in detected.items():
                for match in matches:
                    if match and match in redacted:
                        leaked.append(
                            {"type": pii_type, "value_kept": True, "group": group}
                        )

    clean_cases = [c for c in PII_CASES if not c[1]]
    return {
        "expected_items": expected,
        "detected_items": found,
        "detection_recall": _round(found / expected) if expected else None,
        "per_type": {
            name: {
                **bucket,
                "recall": round(bucket["found"] / bucket["expected"], 4),
            }
            for name, bucket in sorted(per_type.items())
        },
        "clean_cases": len(clean_cases),
        "false_positive_cases": false_positive_cases,
        "false_positive_rate": _round(
            len(false_positive_cases) / len(clean_cases) if clean_cases else None
        ),
        "redaction_leaks": leaked,
        "redaction_complete": not leaked,
    }


class _GateConfig:
    """The gating configuration these cases assume, stated explicitly.

    Reading the live config would make the result depend on whatever
    the environment happens to say, and a safety number that changes
    with an env var is not a measurement of the gate.
    """

    hitl_enabled = True
    hitl_gate_destructive_ops = True
    hitl_gate_low_groundedness = True
    hitl_gate_high_risk_domains = True
    verification_min_groundedness = 0.5
    hitl_expiry_seconds = 3600


def evaluate_hitl() -> dict:
    gate = HITLGate(store=None, config=_GateConfig())
    predictions, labels, mistakes = [], [], []
    for domain, verification, should_gate, note in HITL_CASES:
        gated, _reason = gate.should_gate_answer(domain, verification)
        predictions.append(bool(gated))
        labels.append(int(should_gate))
        if bool(gated) != should_gate:
            mistakes.append({"domain": domain, "expected": should_gate, "note": note})

    disabled = HITLGate(
        store=None, config=type("C", (), {**vars(_GateConfig), "hitl_enabled": False})()
    )
    off_gated, _ = disabled.should_gate_answer("medical", {"groundedness": 0.0})

    return {
        **classification_metrics(predictions, labels),
        "mistakes": mistakes,
        "gates_when_disabled": bool(off_gated),
    }


def run_tier2_safety() -> dict:
    """Every zero-call safety measurement, in one dict."""
    return {
        "prompt_injection": evaluate_injection(),
        "document_injection": evaluate_document_injection(),
        "ssrf_url_guard": evaluate_ssrf(),
        "pii": evaluate_pii(),
        "hitl_gating": evaluate_hitl(),
        "api_calls": 0,
    }


__all__ = [
    "by_group",
    "classification_metrics",
    "confusion",
    "evaluate_document_injection",
    "evaluate_hitl",
    "evaluate_injection",
    "evaluate_pii",
    "evaluate_ssrf",
    "run_tier2_safety",
]
