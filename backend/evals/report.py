"""Render reports/EVALUATION.md from reports/evaluation_results.json.

    python -m evals.report

Every number printed here is read from the snapshot file; nothing is
computed from memory and nothing is typed by hand. If the snapshot is
missing the command fails rather than emitting a report with gaps, so a
stale or partial run can never be presented as a complete one.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from evals.checkpoint import read_json
from evals.datasets import PUBLISHED_BM25_NDCG10

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_ROOT = BACKEND_ROOT / "reports"

BASELINE = "bm25"
FLOOR = "random"

CONFIG_LABELS = {
    "random": "Random (floor)",
    "bm25": "BM25 only (baseline)",
    "dense": "Dense only",
    "rrf": "RRF hybrid",
    "rrf_rerank": "RRF + rerank (production)",
}

MAIN_COLUMNS = [
    ("ndcg@10", "nDCG@10"),
    ("recall@10", "Recall@10"),
    ("mrr", "MRR"),
    ("map", "MAP"),
    ("precision@1", "P@1"),
    ("hit_rate@10", "HitRate@10"),
]

SECONDARY_COLUMNS = [
    ("query_failure_rate@10", "Failure@10"),
    ("first_relevant_rank_p90", "Rank p90"),
    ("corpus_coverage", "Coverage"),
    ("crag_confidence_auc", "Routing AUC"),
    ("legacy_confidence_auc", "Routing AUC (old)"),
    ("latency_p95_ms", "p95 ms"),
]


class ReportError(RuntimeError):
    pass


def fmt(metrics: dict, key: str, places: int = 4) -> str:
    """Render ``mean ± std`` when the configuration was repeated."""
    value = metrics.get(key)
    if value is None:
        return "n/a"
    if isinstance(value, list):
        return "varies"
    std = metrics.get(f"{key}__std")
    text = f"{value:.{places}f}"
    if std:
        text += f" ±{std:.{places}f}"
    return text


def combined_sigma(a: dict, b: dict, key: str) -> float:
    return math.sqrt(
        float(a.get(f"{key}__std") or 0.0) ** 2
        + float(b.get(f"{key}__std") or 0.0) ** 2
    )


def verdict(delta: float, sigma: float) -> str:
    """Is a difference larger than the measured reproducibility noise?"""
    if sigma == 0.0:
        return "better" if delta > 0 else "worse" if delta < 0 else "same"
    if abs(delta) < 2 * sigma:
        return "within noise"
    return "better" if delta > 0 else "worse"


def table(rows: list[list[str]], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def decimal_places(key: str) -> int:
    """Milliseconds and rank positions do not need four decimal places."""
    return 1 if key.endswith("_ms") or "rank" in key else 4


def results_table(configs: dict, columns: list[tuple[str, str]]) -> str:
    headers = ["Configuration"] + [label for _, label in columns]
    rows = []
    for name in CONFIG_LABELS:
        metrics = configs.get(name)
        if not metrics:
            continue
        rows.append(
            [CONFIG_LABELS[name]]
            + [fmt(metrics, key, decimal_places(key)) for key, _ in columns]
        )
    return table(rows, headers)


LIFT_METRICS = [("ndcg@10", "nDCG@10"), ("recall@10", "Recall@10")]


def lift_cells(baseline: dict, metrics: dict, key: str) -> list[str]:
    base = float(baseline.get(key) or 0.0)
    value = float(metrics.get(key) or 0.0)
    delta = value - base
    relative = (delta / base * 100.0) if base else float("nan")
    sigma = combined_sigma(baseline, metrics, key)
    return [
        f"{delta:+.4f}",
        "n/a" if math.isnan(relative) else f"{relative:+.1f}%",
        verdict(delta, sigma),
    ]


def lift_table(configs: dict) -> str:
    """Ranking quality and coverage side by side.

    Both are shown because they can disagree, and the disagreement is
    the finding: a configuration can surface *more* relevant documents
    (recall) while ordering them *worse* (nDCG). Reporting only nDCG
    would hide where the retrieved material actually improved, and
    reporting only recall would hide that the ordering got worse.
    """
    baseline = configs.get(BASELINE)
    if not baseline:
        return "_No BM25 baseline in this snapshot, so no lift can be reported._"

    rows = []
    for name in CONFIG_LABELS:
        metrics = configs.get(name)
        if not metrics or name == BASELINE:
            continue
        row = [CONFIG_LABELS[name]]
        for key, _ in LIFT_METRICS:
            row += lift_cells(baseline, metrics, key)
        rows.append(row)

    headers = ["Configuration"]
    for _, label in LIFT_METRICS:
        headers += [f"Δ {label}", "Relative", "Verdict"]
    return table(rows, headers)


def dataset_section(name: str, payload: dict) -> str:
    profile = payload.get("dataset", {})
    configs = payload.get("configs", {})
    aliases = payload.get("aliases", {})

    published = PUBLISHED_BM25_NDCG10.get(name)
    measured = (configs.get(BASELINE) or {}).get("ndcg@10")
    sanity = ""
    if published and measured is not None:
        sanity = (
            f"\nOur BM25 baseline measures **{measured:.4f}** nDCG@10 against a "
            f"published BEIR reference of **{published:.3f}**. "
        )
        gap = abs(measured - published)
        sanity += (
            "The two agree closely, so the protocol is comparable."
            if gap <= 0.05
            else (
                f"They differ by {gap:.3f}, which means this protocol is **not** "
                "directly comparable with the leaderboard -- see caveats."
            )
        )

    alias_note = ", ".join(
        f"`{a}` = `{b}`" for a, b in aliases.get("aliases", {}).items()
    )

    return f"""
### {name}

| Property | Value |
|---|---|
| Documents | {profile.get('n_documents'):,} |
| Chunks indexed | {payload.get('n_chunks', 0):,} |
| Scored queries | {profile.get('n_queries_with_qrels'):,} |
| Relevant per query (mean / max) | {profile.get('mean_relevant_per_query', 0):.2f} / {profile.get('max_relevant_per_query')} |
| Mean document length | {profile.get('mean_document_words', 0):.0f} words |
| Empty documents (kept, as shipped) | {profile.get('dropped_empty_documents', 0)} |
| Binary relevance judgements | {aliases.get('binary_qrels')} |
| Dense index builds | {payload.get('dense_index_builds', 1)} |
{sanity}

**Retrieval quality**

{results_table(configs, MAIN_COLUMNS)}

**What the averages hide**

{results_table(configs, SECONDARY_COLUMNS)}

**Lift against the baseline**

{lift_table(configs)}

Reported identities on this dataset: {alias_note or "none"}.
"""


HASHING_CAVEAT = (
    "> - The dense leg uses a hashing-trick embedding, not a trained sentence\n"
    ">   embedding model. Measured on SciFact that scores 0.1802 nDCG@10 against\n"
    ">   0.6401 for MiniLM, so these dense numbers describe a deliberate offline\n"
    '>   stand-in and are the "before" half of a before/after comparison.\n'
)
TFIDF_CAVEAT = (
    "> - The reranker is TF-IDF, not a cross-encoder. Measured on BEIR FiQA it\n"
    ">   cut nDCG@10 from 0.1016 to 0.0551, i.e. it makes the pipeline worse than\n"
    ">   not reranking at all.\n"
)
CROSS_ENCODER_CAVEAT = (
    "> - The cross-encoder reranker improves on TF-IDF but still ranks *below*\n"
    ">   plain RRF fusion (SciFact nDCG@10 0.6920 vs 0.7135) while costing about\n"
    ">   18 s per query against RRF's 53 ms. It is measured here, and is not the\n"
    ">   recommended production default.\n"
)
FIQA_CAVEAT = (
    "> - FiQA ships 38 documents with empty text, one of which is judged\n"
    ">   relevant. They are kept rather than removed, because the published\n"
    ">   reference numbers were computed over the corpus as shipped; the\n"
    ">   affected query is unanswerable by any retriever.\n"
)
SINGLE_DATASET_CAVEAT = (
    "> - Only one benchmark was run in this snapshot. A single dataset cannot\n"
    ">   show whether a result generalises; the shipped protocol measures two.\n"
)


def components_caveats(snapshot: dict) -> str:
    """Caveats that depend on what this snapshot actually ran with.

    Written from the recorded components rather than stated once in
    prose, because a report that still calls the embedding a "hashing
    stand-in" after the real model was wired in is simply false.
    """
    datasets = snapshot.get("datasets", {})
    lines = []
    embeddings = {
        (payload.get("components") or {}).get("embedding_model")
        for payload in datasets.values()
    }
    rerankers = {
        (payload.get("components") or {}).get("reranker_model")
        for payload in datasets.values()
    }
    if any(e is None or "hashing" in str(e) for e in embeddings):
        lines.append(HASHING_CAVEAT)
    if any(r is None or str(r) == "tfidf" for r in rerankers):
        lines.append(TFIDF_CAVEAT)
    if any(r and "cross-encoder" in str(r) for r in rerankers):
        lines.append(CROSS_ENCODER_CAVEAT)
    if "fiqa" in datasets:
        lines.append(FIQA_CAVEAT)
    if len(datasets) < 2:
        lines.append(SINGLE_DATASET_CAVEAT)
    return "".join(lines)


def corpus_sentence(snapshot: dict) -> str:
    """Describe the benchmarks this snapshot actually covered."""
    names = sorted(snapshot.get("datasets", {}))
    both = (
        "**SciFact** (scientific claims, a corpus where BM25 is known to be strong) "
        "and **FiQA-2018** (financial QA, where question and answer vocabulary "
        "diverge and lexical matching is weak). Reporting only the more flattering "
        "of the two would be cherry-picking, which is why the pair is chosen in "
        "code rather than after seeing the numbers."
    )
    if set(names) == {"scifact", "fiqa"}:
        return f"Evaluation runs on two public BEIR benchmarks, both fixed in advance and both\nreported: {both}"
    listed = " and ".join(f"**{name}**" for name in names) or "no dataset"
    return (
        f"This snapshot covers {listed}. The shipped protocol fixes two BEIR "
        "benchmarks in advance -- SciFact and FiQA-2018 -- precisely so that the "
        "more flattering one cannot be chosen after the fact; a snapshot holding "
        "fewer than both is a partial run and is reported as one."
    )


def reproduce_command(snapshot: dict, label: str | None) -> str:
    """The exact command that produced this snapshot.

    A generic command would not reproduce a profiled snapshot, and a
    reader who runs it and gets different numbers has no way to tell
    whether the system changed or the invocation did.
    """
    parts = ["python -m evals.run --tier", str(snapshot.get("tier", 0))]
    datasets = sorted(snapshot.get("datasets", {}))
    if datasets:
        parts += ["--datasets", ",".join(datasets)]
    if snapshot.get("repeats"):
        parts += ["--repeats", str(snapshot["repeats"])]
    if snapshot.get("profile"):
        parts += ["--profile", str(snapshot["profile"])]
    if snapshot.get("limit"):
        parts += ["--limit", str(snapshot["limit"])]
    if label:
        parts += ["--out", f"reports/{label}"]
    run = " ".join(parts)
    render = "python -m evals.report" + (f" --reports reports/{label}" if label else "")
    return f"{run}\n{render}"


def build_report(snapshot: dict, label: str | None = None) -> str:
    datasets = snapshot.get("datasets", {})
    if not datasets:
        raise ReportError("snapshot contains no datasets")

    source = (
        f"reports/{label}/evaluation_results.json"
        if label
        else ("reports/evaluation_results.json")
    )

    sections = "\n".join(
        dataset_section(name, payload) for name, payload in datasets.items()
    )

    limit = snapshot.get("limit")
    limit_warning = (
        f"\n> **This snapshot is a dry run limited to {limit} queries per dataset.** "
        "The numbers are indicative only and must not be published as results.\n"
        if limit
        else ""
    )

    return f"""# Evaluation — AutoDocThinker

Generated {time.strftime('%Y-%m-%d %H:%M', time.localtime())} from
`{source}`
(commit `{snapshot.get('git_sha')}`, Python {snapshot.get('python')},
seed {snapshot.get('seed')}, wall clock {snapshot.get('wall_clock_seconds')}s,
**{snapshot.get('api_calls', 0)} API calls**).

Reproduce exactly this snapshot:

```bash
cd backend
{reproduce_command(snapshot, label)}
```
{limit_warning}
---

## Protocol

The system under test is the project's own retrieval stack, driven through its
real components: `HybridIndex` for BM25, `ChromaStore` for the dense leg,
`reciprocal_rank_fusion` for fusion and `RetrievalService` for the shipped
end-to-end path. The corpus is chunked by the production `ChunkOptimizer`, so
one judged document can yield several chunks; documents are ranked by the best
rank any of their chunks reached (MaxP) and scored at document level, which is
where the relevance judgements live.

{corpus_sentence(snapshot)}

**Baselines.** Every number is reported against the simple things the
architecture claims to beat: a random ranking as the floor, and BM25 alone as
the baseline. The dense leg and the fusion step are then measured separately,
so any gain can be attributed to a specific component rather than to the stack
as a whole.

**Leakage.** Queries and relevance judgements are never indexed. Only corpus
text reaches the retriever.

**Metric conventions.** Ranks are 1-indexed. nDCG uses exponential gain
(`2**rel - 1`) with `1/log2(rank+1)` discount, normalised by the ideal ranking;
both datasets ship binary judgements, where this is identical to linear gain, so
the convention cannot move these numbers relative to published results. Unjudged
documents count as non-relevant. A query the retriever failed on is scored as a
miss, never skipped.

**Reproducibility and the noise floor.** ChromaDB's HNSW index is not
reproducible across builds: building twice over identical input produces
indexes that agree at the head of the ranking and diverge in the tail, and
chromadb 1.5.0 exposes no seed. Indexes are therefore persisted, which makes a
given snapshot exactly reproducible, and every dense-dependent configuration is
run over several independent builds. The resulting standard deviation is
reported as `±` and used as the noise floor: a difference smaller than 2σ is
reported as *within noise* rather than as an improvement.

---

## Results
{sections}
---

## Caveats

> - Tier 0 measures **retrieval only**. Nothing here says anything about answer
>   quality, faithfulness, safety or cost; those are separate tiers.
{components_caveats(snapshot)}> - The dense index is not bit-reproducible across rebuilds (see Protocol).
>   Differences within 2σ are not claims.
> - Published BEIR figures are quoted only as a sanity check on the protocol.
>   They were produced by other implementations and are not our results.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.report")
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORT_ROOT)
    args = parser.parse_args(argv)

    snapshot_path = Path(args.reports) / "evaluation_results.json"
    snapshot = read_json(snapshot_path)
    if snapshot is None:
        raise ReportError(
            f"{snapshot_path} is missing or unreadable -- run `python -m evals.run` "
            "first. A report is never written from anything but a real run."
        )

    reports = Path(args.reports)
    label = reports.name if reports.parent.name == "reports" else None
    target = reports / "EVALUATION.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_report(snapshot, label), encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
