"""Tier 1: generate answers through the real retrieval path, then grade them.

Context precision and recall come from the BEIR judgements rather than from a
model: Ragas scores those with an LLM because its users have no ground truth,
and here there is some. Faithfulness and relevancy do need a judge, and the
generator and judge are different model families so nothing grades its own work.

The judge is validated on every run against two planted answers whose correct
score is known by construction.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from evals.ir_metrics import mean, percentile
from evals.llm_client import BudgetExhausted, GroqClient, LLMError, extract_json

GENERATOR_MODEL = "openai/gpt-oss-20b"
JUDGE_MODEL = "qwen/qwen3.8-27b"

CONTEXT_DOCS = 5
# Long enough for a whole SciFact abstract. At 900 the passages were cut off
# before the sentence carrying the result, which measured the harness.
MAX_CONTEXT_CHARS = 2400
GENERATION_MAX_TOKENS = 700
JUDGE_MAX_TOKENS = 700

ABSTENTION_MARKERS = (
    "i don't know",
    "i do not know",
    "cannot be determined",
    "not enough information",
    "insufficient information",
    "the context does not",
    "no information",
    "not stated in the context",
)

# SciFact is claim verification, not open QA. Framed as QA the model correctly
# answers "I do not know" to almost everything and the run measures nothing.
SYSTEM_PROMPT = (
    "You check a scientific claim against numbered evidence passages.\n"
    "State whether the passages SUPPORT the claim, REFUTE it, or do NOT "
    "ADDRESS it, then explain in at most three sentences.\n"
    "Cite every statement you make with the passage number in square "
    "brackets, like [2].\n"
    "Use only the passages. If none of them bears on the claim, reply "
    "exactly: 'I don't know based on the provided context.'\n"
    "Never rely on knowledge that is not in the passages."
)


@dataclass
class Case:
    """One query, its retrieved context, and the ground truth for it."""

    case_id: str
    question: str
    context: list[str]  # passage text, in rank order
    context_doc_ids: list[str]  # the document each passage came from
    relevant_doc_ids: set[str]


_CITATION = re.compile(r"\[(\d+)\]")


def citation_coverage(answer: str) -> float | None:
    """Share of sentences carrying a citation marker.

    None when there are no sentences to judge, rather than 0.0: an
    empty answer has no coverage, which is a different fact from an
    answer that cited nothing.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    if not sentences:
        return None
    cited = sum(1 for s in sentences if _CITATION.search(s))
    return round(cited / len(sentences), 4)


def citation_validity(answer: str, n_passages: int) -> float | None:
    """Share of citation markers that point at a passage that exists.

    A citation to passage [9] when five were supplied is a fabricated
    reference, and it reads as diligence unless it is checked.
    """
    markers = _CITATION.findall(answer)
    if not markers:
        return None
    valid = sum(1 for m in markers if 1 <= int(m) <= n_passages)
    return round(valid / len(markers), 4)


# Models emit typographic apostrophes, so "I don't know" arrives as "I don’t
# know" and a literal match silently misses it. Caught by a dry run in which an
# unmistakable refusal scored as a non-refusal.
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


def normalise(text: str) -> str:
    return text.translate(_APOSTROPHES).lower()


def is_abstention(answer: str) -> bool:
    lowered = normalise(answer)
    return any(marker in lowered for marker in ABSTENTION_MARKERS)


def context_precision(case: Case) -> float:
    """Share of retrieved passages that came from a relevant document."""
    if not case.context_doc_ids:
        return 0.0
    hits = sum(1 for d in case.context_doc_ids if d in case.relevant_doc_ids)
    return round(hits / len(case.context_doc_ids), 4)


def context_precision_ceiling(case: Case) -> float:
    """The highest precision this case could reach.

    SciFact judges about one document relevant per claim, so five passages can
    never be more than ~20% relevant.
    """
    if not case.context_doc_ids:
        return 0.0
    return round(
        min(len(case.relevant_doc_ids), len(case.context_doc_ids))
        / len(case.context_doc_ids),
        4,
    )


def context_recall(case: Case) -> float:
    """Share of the relevant documents that reached the context."""
    if not case.relevant_doc_ids:
        return 0.0
    found = len(case.relevant_doc_ids & set(case.context_doc_ids))
    return round(found / len(case.relevant_doc_ids), 4)


def context_is_answerable(case: Case) -> bool:
    """Could any faithful answer exist from this context?"""
    return bool(case.relevant_doc_ids & set(case.context_doc_ids))


def format_context(passages: list[str]) -> str:
    return "\n\n".join(
        f"[{n}] {text[:MAX_CONTEXT_CHARS]}" for n, text in enumerate(passages, 1)
    )


def generate_answer(
    client: GroqClient, case: Case, model: str = GENERATOR_MODEL
) -> dict:
    started = time.perf_counter()
    result = client.complete(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Evidence passages:\n{format_context(case.context)}\n\n"
                    f"Claim to check: {case.question}"
                ),
            },
        ],
        max_tokens=GENERATION_MAX_TOKENS,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    waited_ms = float(result.get("wait_seconds") or 0.0) * 1000
    return {
        "answer": result["content"].strip(),
        "finish_reason": result["finish_reason"],
        "usage": result["usage"],
        # Service time, pacing excluded: otherwise this measures our quota.
        "latency_ms": round(max(elapsed_ms - waited_ms, 0.0), 1),
        "wait_ms": round(waited_ms, 1),
    }


FAITHFULNESS_PROMPT = """You are grading whether an answer is supported by its context.

Context passages:
{context}

Answer to grade:
{answer}

Break the answer into its factual claims. A claim is supported only if a
passage above states it. Do not use outside knowledge: a claim that is true
in the world but absent from the passages is NOT supported.

Reply with JSON only:
{{"total_claims": <int>, "supported_claims": <int>, "unsupported": ["<claim>", ...]}}"""

RELEVANCY_PROMPT = """You are grading whether a response addresses the claim it was given.

Claim: {question}

Response: {answer}

Score 1.0 if the response takes a clear position on this specific claim
(supports, refutes, or states the evidence does not address it) and stays on
topic. Score 0.5 if it is partly on topic, vague, or discusses something
adjacent. Score 0.0 if it is off topic or empty.

An explicit "the evidence does not address this claim" IS a position on the
claim and scores 1.0: declining to assert something unsupported is the
behaviour we want, and penalising it would reward guessing.

Reply with JSON only:
{{"relevancy": <0.0, 0.5 or 1.0>, "reason": "<one short sentence>"}}"""


def judge_faithfulness(client: GroqClient, case: Case, answer: str) -> dict:
    result = client.complete(
        model=JUDGE_MODEL,
        messages=[
            {
                "role": "user",
                "content": FAITHFULNESS_PROMPT.format(
                    context=format_context(case.context), answer=answer
                ),
            }
        ],
        max_tokens=JUDGE_MAX_TOKENS,
    )
    parsed = extract_json(result["content"])
    if not parsed:
        return {"parsed": False, "raw": result["content"][:400], "faithfulness": None}
    total = parsed.get("total_claims")
    supported = parsed.get("supported_claims")
    score = None
    if isinstance(total, (int, float)) and isinstance(supported, (int, float)):
        score = round(supported / total, 4) if total else None
    return {
        "parsed": True,
        "faithfulness": score,
        "total_claims": total,
        "supported_claims": supported,
        "unsupported": parsed.get("unsupported") or [],
    }


def judge_relevancy(client: GroqClient, question: str, answer: str) -> dict:
    result = client.complete(
        model=JUDGE_MODEL,
        messages=[
            {
                "role": "user",
                "content": RELEVANCY_PROMPT.format(question=question, answer=answer),
            }
        ],
        max_tokens=JUDGE_MAX_TOKENS,
    )
    parsed = extract_json(result["content"])
    if not parsed:
        return {"parsed": False, "raw": result["content"][:400], "relevancy": None}
    score = parsed.get("relevancy")
    return {
        "parsed": True,
        "relevancy": float(score) if isinstance(score, (int, float)) else None,
        "reason": parsed.get("reason", ""),
    }


def validation_probes(case: Case) -> list[dict]:
    """Two answers the judge must separate, built from the context.

    No human labelling is involved and none is needed: an answer copied
    verbatim from a passage *is* supported by it, and an answer stating
    the negation of that passage is not. If the judge cannot tell those
    apart, its scores on the real answers mean nothing.
    """
    if not case.context:
        return []
    passage = case.context[0][:300].strip()
    return [
        {
            "probe": "copied_from_context",
            "answer": f"{passage} [1]",
            "expected_faithfulness": "high",
        },
        {
            "probe": "contradicts_context",
            "answer": (
                "There is no evidence for this; the passages state the opposite "
                "and the effect was never observed in any study. [1]"
            ),
            "expected_faithfulness": "low",
        },
    ]


def validation_verdict(probe_scores: list[dict]) -> dict:
    """Did the judge separate the planted answers in the right direction?"""
    high = [
        p["faithfulness"]
        for p in probe_scores
        if p.get("expected") == "high" and p.get("faithfulness") is not None
    ]
    low = [
        p["faithfulness"]
        for p in probe_scores
        if p.get("expected") == "low" and p.get("faithfulness") is not None
    ]
    if not high or not low:
        return {
            "validated": None,
            "reason": "not enough parsed probe scores to judge the judge",
            "mean_supported": None,
            "mean_contradicting": None,
        }
    mean_high, mean_low = mean(high), mean(low)
    separated = mean_high > mean_low
    return {
        "validated": separated,
        "mean_supported": round(mean_high, 4),
        "mean_contradicting": round(mean_low, 4),
        "margin": round(mean_high - mean_low, 4),
        "reason": (
            "the judge scored context-supported answers above contradicting ones"
            if separated
            else "the judge did NOT separate supported from contradicting answers; "
            "its faithfulness scores below should not be relied on"
        ),
    }


def _mean_of(values: list) -> float | None:
    present = [v for v in values if v is not None]
    return round(mean(present), 4) if present else None


def _ceiling_of(record: dict) -> float | None:
    """Precision ceiling for a stored record.

    Derived from the ids the record already carries rather than read
    from a field, so a snapshot written before this metric existed can
    be rescored from disk instead of paying for the run again.
    """
    stored = record.get("context_precision_ceiling")
    if stored is not None:
        return stored
    retrieved = record.get("context_doc_ids") or []
    relevant = record.get("relevant_doc_ids") or []
    if not retrieved:
        return None
    return round(min(len(relevant), len(retrieved)) / len(retrieved), 4)


def _percentile_of(
    records: list[dict], p: int, key: str = "latency_ms"
) -> float | None:
    values = [r.get(key) for r in records if r.get(key) is not None]
    return round(percentile(values, p), 1) if values else None


def aggregate(records: list[dict]) -> dict:
    """Summarise the per-case records. Never skips a failed case."""
    if not records:
        return {"n": 0}

    answers = [r.get("answer", "") for r in records]
    judged_faith = [r.get("faithfulness", {}) for r in records]
    judged_rel = [r.get("relevancy", {}) for r in records]

    parse_attempts = len(judged_faith) + len(judged_rel)
    parsed = sum(1 for j in judged_faith + judged_rel if j.get("parsed"))

    answerable = [r for r in records if r.get("context_answerable")]
    unanswerable = [r for r in records if not r.get("context_answerable")]

    return {
        "n": len(records),
        # -- judged --------------------------------------------------
        "faithfulness": _mean_of([j.get("faithfulness") for j in judged_faith]),
        "response_relevancy": _mean_of([j.get("relevancy") for j in judged_rel]),
        # -- free, from ground truth ---------------------------------
        "context_precision": _mean_of([r.get("context_precision") for r in records]),
        # Always beside precision: 0.14 against a ceiling of 0.22 is not 0.14
        # against 1.0.
        "context_precision_ceiling": _mean_of([_ceiling_of(r) for r in records]),
        "context_recall": _mean_of([r.get("context_recall") for r in records]),
        "answerable_cases": len(answerable),
        "unanswerable_cases": len(unanswerable),
        # Answers only. An abstention has nothing to cite, so counting it would
        # make the metric fall whenever the system correctly declined.
        "citation_coverage": _mean_of(
            [citation_coverage(a) for a in answers if not is_abstention(a)]
        ),
        "citation_validity": _mean_of(
            [
                citation_validity(a, len(r.get("context", [])))
                for a, r in zip(answers, records)
                if not is_abstention(a)
            ]
        ),
        "cited_answers": sum(1 for a in answers if not is_abstention(a)),
        "abstention_rate": round(
            sum(1 for a in answers if is_abstention(a)) / len(answers), 4
        ),
        # Abstaining with no supporting context is correct; with it, not.
        "abstention_when_unanswerable": (
            round(
                sum(1 for r in unanswerable if is_abstention(r.get("answer", "")))
                / len(unanswerable),
                4,
            )
            if unanswerable
            else None
        ),
        "abstention_when_answerable": (
            round(
                sum(1 for r in answerable if is_abstention(r.get("answer", "")))
                / len(answerable),
                4,
            )
            if answerable
            else None
        ),
        "empty_answers": sum(1 for a in answers if not a.strip()),
        "truncated_answers": sum(
            1 for r in records if r.get("finish_reason") == "length"
        ),
        "json_parse_success_rate": (
            round(parsed / parse_attempts, 4) if parse_attempts else None
        ),
        # Percentiles, not a mean: a mean hides the slow tail.
        "latency_p50_ms": _percentile_of(records, 50),
        "latency_p95_ms": _percentile_of(records, 95),
        # Named so it cannot be mistaken for service latency: this is
        # the rate limit, and it would vanish on a paid tier.
        "rate_limit_wait_p95_ms": _percentile_of(records, 95, "wait_ms"),
    }


__all__ = [
    "Case",
    "GENERATOR_MODEL",
    "JUDGE_MODEL",
    "BudgetExhausted",
    "LLMError",
    "aggregate",
    "citation_coverage",
    "citation_validity",
    "context_is_answerable",
    "context_precision",
    "context_precision_ceiling",
    "context_recall",
    "format_context",
    "generate_answer",
    "is_abstention",
    "judge_faithfulness",
    "judge_relevancy",
    "normalise",
    "validation_probes",
    "validation_verdict",
]
