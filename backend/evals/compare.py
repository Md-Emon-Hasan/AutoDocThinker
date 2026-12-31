"""Compare several evaluation snapshots and attribute the change.

    python -m evals.compare before baseline improved

Each snapshot is one directory under ``reports/``. Showing them side by
side is the point: a single "we improved retrieval by X%" hides which
change bought what, and an unattributed improvement is one nobody can
defend in a follow-up question.

Nothing here recomputes a metric. Every number is read from a snapshot
that a real run wrote, and a snapshot that is missing is reported as
missing rather than filled in.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from evals.checkpoint import read_json
from evals.ir_metrics import stdev

SNAPSHOT_FILE = "evaluation_results.json"

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_ROOT = BACKEND_ROOT / "reports"
DEFAULT_LABELS = ("before", "baseline", "improved")

CONFIG_ROWS = [
    ("random", "Random (floor)"),
    ("bm25", "BM25 only"),
    ("dense", "Dense only"),
    ("rrf", "RRF hybrid"),
    ("rrf_rerank", "RRF + rerank"),
]

HEADLINE_METRICS = [("ndcg@10", "nDCG@10"), ("recall@10", "Recall@10")]


class ComparisonError(RuntimeError):
    pass


def load_snapshots(report_root: Path, labels: list[str]) -> dict[str, dict]:
    """Read one snapshot per label, failing loudly on any that is absent."""
    snapshots: dict[str, dict] = {}
    missing: list[str] = []
    for label in labels:
        payload = read_json(Path(report_root) / label / SNAPSHOT_FILE)
        if payload is None:
            missing.append(label)
        else:
            snapshots[label] = payload
    if missing:
        raise ComparisonError(
            f"no snapshot for {missing} under {report_root}. Run "
            "`python -m evals.run --out reports/<label>` first; a comparison "
            "is never rendered from a label that was not measured."
        )
    return snapshots


def datasets_in(snapshots: dict[str, dict]) -> list[str]:
    """Datasets present in every snapshot, so no column is half-empty."""
    sets = [set(snap.get("datasets", {})) for snap in snapshots.values()]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def metric_of(snapshot: dict, dataset: str, config: str, metric: str):
    configs = snapshot.get("datasets", {}).get(dataset, {}).get("configs", {})
    return configs.get(config, {}).get(metric)


def spread_of(snapshot: dict, dataset: str, config: str, metric: str) -> float:
    configs = snapshot.get("datasets", {}).get(dataset, {}).get("configs", {})
    return float(configs.get(config, {}).get(f"{metric}__std") or 0.0)


def components_of(snapshot: dict, dataset: str) -> dict:
    return snapshot.get("datasets", {}).get(dataset, {}).get("components", {}) or {}


def comparability_warnings(snapshots: dict[str, dict], dataset: str) -> list[str]:
    """Protocol differences that make two columns not directly comparable.

    These are reported rather than silently tolerated: the scores alone
    give a reader no way to tell that one column reranked a pool three
    times deeper than another.
    """
    warnings: list[str] = []
    depths = {
        label: components_of(snap, dataset).get("rerank_candidates")
        for label, snap in snapshots.items()
    }
    known = {label: d for label, d in depths.items() if d is not None}
    if len(set(known.values())) > 1:
        warnings.append(
            "reranker pool depth differs between snapshots "
            + ", ".join(f"{label}={depth}" for label, depth in sorted(known.items()))
            + " -- only the reranked configuration is affected."
        )
    unrecorded = sorted(label for label, d in depths.items() if d is None)
    if unrecorded and known:
        warnings.append(
            f"reranker pool depth was not recorded for {unrecorded}; it predates "
            "that field being written into snapshots."
        )

    shas = {snap.get("git_sha") for snap in snapshots.values()}
    components = [components_of(snap, dataset) for snap in snapshots.values()]
    differ = any(c != components[0] for c in components[1:])
    if len(snapshots) > 1 and len(shas) == 1 and differ:
        warnings.append(
            f"all snapshots report commit {shas.pop()}, yet their components "
            "differ -- the changes were in the working tree, so the commit "
            "does not identify these columns. The components row does."
        )

    stemmers = {
        label: components_of(snap, dataset).get("stemmer")
        for label, snap in snapshots.items()
    }
    if len({s for s in stemmers.values() if s}) > 1:
        warnings.append(
            "stemmer differs between snapshots: "
            + ", ".join(f"{k}={v}" for k, v in sorted(stemmers.items()) if v)
        )
    return warnings


def table(rows: list[list[str]], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def fmt(value, spread: float = 0.0) -> str:
    if value is None:
        return "--"
    if isinstance(value, list):
        return "varies"
    text = f"{value:.4f}"
    return text + (f" ±{spread:.4f}" if spread else "")


def stage_table(
    snapshots: dict[str, dict], labels: list[str], dataset: str, metric: str, configs
) -> str:
    """One row per configuration, one column per snapshot."""
    headers = ["Configuration"] + labels
    rows = []
    for config, label_text in configs:
        row = [label_text]
        for snapshot_label in labels:
            snapshot = snapshots[snapshot_label]
            row.append(
                fmt(
                    metric_of(snapshot, dataset, config, metric),
                    spread_of(snapshot, dataset, config, metric),
                )
            )
        rows.append(row)
    return table(rows, headers)


def attribution_table(
    snapshots: dict[str, dict], labels: list[str], dataset: str, metric: str, configs
) -> str:
    """What each successive change bought, for each configuration."""
    if len(labels) < 2:
        return "_At least two snapshots are needed to attribute a change._"

    headers = ["Configuration"]
    for earlier, later in zip(labels, labels[1:]):
        headers += [f"{earlier} → {later}", "verdict"]
    headers += ["total"]

    rows = []
    for config, label_text in configs:
        row = [label_text]
        first = metric_of(snapshots[labels[0]], dataset, config, metric)
        last = metric_of(snapshots[labels[-1]], dataset, config, metric)
        for earlier, later in zip(labels, labels[1:]):
            before_value = metric_of(snapshots[earlier], dataset, config, metric)
            after_value = metric_of(snapshots[later], dataset, config, metric)
            if before_value is None or after_value is None:
                row += ["--", "--"]
                continue
            delta = after_value - before_value
            sigma = math.sqrt(
                spread_of(snapshots[earlier], dataset, config, metric) ** 2
                + spread_of(snapshots[later], dataset, config, metric) ** 2
            )
            row += [f"{delta:+.4f}", verdict(delta, sigma)]
        if first is None or last is None or not first:
            row.append("--")
        else:
            row.append(f"{(last - first) / first * 100:+.1f}%")
        rows.append(row)
    return table(rows, headers)


def verdict(delta: float, sigma: float) -> str:
    if sigma and abs(delta) < 2 * sigma:
        return "noise"
    if delta > 0:
        return "better"
    if delta < 0:
        return "worse"
    return "same"


def noise_floor(snapshot: dict, dataset: str, metric: str) -> float | None:
    """Largest per-configuration spread seen in a snapshot.

    Used as the reference noise floor when a later snapshot was run with
    fewer repeats: index construction is what varies, and that does not
    become more stable just because fewer builds were measured.
    """
    configs = snapshot.get("datasets", {}).get(dataset, {}).get("configs", {})
    spreads = [
        float(metrics.get(f"{metric}__std") or 0.0)
        for metrics in configs.values()
        if isinstance(metrics, dict)
    ]
    return max(spreads) if spreads else None


def repeats_of(snapshot: dict, dataset: str) -> int | None:
    return snapshot.get("datasets", {}).get(dataset, {}).get("dense_index_builds")


def provenance_table(snapshots: dict[str, dict], labels: list[str]) -> str:
    """What each snapshot actually was, so a column can be identified.

    Without this a reader has three columns of numbers and no way to
    tell which code and which components produced them.
    """
    fields = [
        ("git_sha", "Commit"),
        ("embedding_model", "Embedding"),
        ("reranker_model", "Reranker"),
        ("repeats", "Index builds"),
        ("wall_clock_seconds", "Wall clock (s)"),
        ("api_calls", "API calls"),
    ]
    rows = []
    for key, label in fields:
        row = [label]
        for snapshot_label in labels:
            value = snapshots[snapshot_label].get(key)
            row.append("--" if value is None else str(value))
        rows.append(row)
    return table(rows, ["Property"] + labels)


def cost_table(snapshots: dict[str, dict], labels: list[str], dataset: str) -> str:
    """Query latency beside quality.

    A configuration that wins on nDCG while costing two orders of
    magnitude more per query has not necessarily won anything, and that
    trade-off is invisible in a quality table.
    """
    rows = []
    for config, label_text in CONFIG_ROWS:
        row = [label_text]
        for snapshot_label in labels:
            value = metric_of(
                snapshots[snapshot_label], dataset, config, "latency_p95_ms"
            )
            row.append("--" if value is None else f"{value:,.1f}")
        rows.append(row)
    return table(rows, ["Configuration"] + labels)


def components_table(
    snapshots: dict[str, dict], labels: list[str], dataset: str
) -> str:
    """The components each column actually ran with.

    This is what identifies a column when the commit does not -- a
    working-tree change leaves every snapshot reporting the same sha.
    """
    keys = sorted(
        set().union(*(set(components_of(snapshots[la], dataset)) for la in labels))
        - {"embedding_cache"}
    )
    if not keys:
        return "_No components were recorded in these snapshots._"
    rows = []
    for key in keys:
        row = [f"`{key}`"]
        for label in labels:
            value = components_of(snapshots[label], dataset).get(key)
            row.append("--" if value is None else str(value))
        rows.append(row)
    return table(rows, ["Component"] + labels)


def dataset_section(snapshots: dict[str, dict], labels: list[str], dataset: str) -> str:
    warnings = comparability_warnings(snapshots, dataset)
    warning_block = (
        "\n".join(f"> ⚠ {text}" for text in warnings)
        if warnings
        else "> No protocol differences were detected between these snapshots."
    )

    blocks = []
    for metric, metric_label in HEADLINE_METRICS:
        blocks.append(
            f"**{metric_label}**\n\n"
            + stage_table(snapshots, labels, dataset, metric, CONFIG_ROWS)
            + "\n\n**What each step bought — "
            + metric_label
            + "**\n\n"
            + attribution_table(snapshots, labels, dataset, metric, CONFIG_ROWS)
        )

    floors = {
        label: noise_floor(snapshots[label], dataset, "ndcg@10") for label in labels
    }
    floor_line = ", ".join(
        f"{label}: ±{value:.4f}" if value is not None else f"{label}: --"
        for label, value in floors.items()
    )
    body = "\n\n".join(blocks)

    return f"""
### {dataset}

{warning_block}

**Components**

{components_table(snapshots, labels, dataset)}

{body}

**Query latency p95 (ms)**

{cost_table(snapshots, labels, dataset)}

Measured noise floor (largest per-configuration σ on nDCG@10) — {floor_line}.
A change smaller than twice the relevant σ is reported as `noise`, not as a win.
"""


def build_comparison(snapshots: dict[str, dict], labels: list[str]) -> str:
    datasets = datasets_in(snapshots)
    if not datasets:
        raise ComparisonError(
            "no dataset is present in every snapshot, so there is nothing to "
            "compare. Re-run the missing dataset rather than comparing "
            "half-populated columns."
        )

    sections = "\n".join(
        dataset_section(snapshots, labels, dataset) for dataset in datasets
    )
    skipped = sorted(
        set().union(*(set(s.get("datasets", {})) for s in snapshots.values()))
        - set(datasets)
    )
    skipped_note = (
        f"\n> Measured in some snapshots but not all, so not compared here: "
        f"{', '.join(skipped)}.\n"
        if skipped
        else ""
    )

    return f"""# Evaluation — what each change bought

Generated {time.strftime('%Y-%m-%d %H:%M', time.localtime())} from
{', '.join(f'`reports/{label}/{SNAPSHOT_FILE}`' for label in labels)}.
Every number is read from a snapshot a real run wrote; nothing here is
recomputed and nothing is typed by hand.

## Snapshots

{provenance_table(snapshots, labels)}
{skipped_note}
---

## Results
{sections}"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.compare")
    parser.add_argument("labels", nargs="*", default=list(DEFAULT_LABELS))
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    labels = list(args.labels) or list(DEFAULT_LABELS)
    snapshots = load_snapshots(args.reports, labels)
    target = args.out or (Path(args.reports) / "COMPARISON.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_comparison(snapshots, labels), encoding="utf-8")
    print(f"wrote {target}")
    return 0


__all__ = [
    "ComparisonError",
    "build_comparison",
    "components_table",
    "cost_table",
    "dataset_section",
    "main",
    "provenance_table",
    "attribution_table",
    "comparability_warnings",
    "components_of",
    "datasets_in",
    "fmt",
    "load_snapshots",
    "metric_of",
    "noise_floor",
    "repeats_of",
    "spread_of",
    "stage_table",
    "stdev",
    "table",
    "verdict",
]


if __name__ == "__main__":
    raise SystemExit(main())
