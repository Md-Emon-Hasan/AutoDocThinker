"""One command to run the evaluation suite.

    python -m evals.run --tier 0                     # full Tier 0, both datasets
    python -m evals.run --tier 0 --limit 20          # dry run on 20 queries
    python -m evals.run --tier 0 --rescore           # recompute, zero retrieval
    python -m evals.run --download                   # fetch the corpora only

Tier 0 issues no API calls at all: every number comes from the project's
own retrieval components plus arithmetic over the qrels. The expensive
tiers are gated separately so that a free run can never silently become
a paid one -- they have their own entry points, evals.run_tier1 and
evals.run_jailbreak, and neither is reachable from this one.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

# Chroma's telemetry client is noisy and, in this version, raises on every
# event. Silence it before chromadb is imported anywhere.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


def _use_all_cpu_threads() -> int | None:
    """Let torch use every logical core for the evaluation run.

    Torch defaults to physical cores, which on this 2-core/4-thread
    machine left half the CPU idle: measured 5.34 cross-encoder pairs/s
    at 2 threads against 7.79/s at 4. Set only here, never in the
    application: a web server should not grab every core.
    """
    try:
        import torch
    except ImportError:
        return None
    threads = os.cpu_count() or 1
    torch.set_num_threads(threads)
    return threads


from evals.checkpoint import (  # noqa: E402
    ExclusiveLock,
    LockHeldError,
    atomic_write_json,
    read_json,
)
from evals.datasets import SUPPORTED, BeirDataset, download, load  # noqa: E402
from evals.ir_metrics import alias_report  # noqa: E402
from evals.retrieval_eval import (  # noqa: E402
    CONFIGS,
    run_dataset,
    score_persisted_runs,
)
from evals.safety_eval import run_tier2_safety  # noqa: E402

# Named component sets so a snapshot records which one produced it.
PROFILES = {
    "baseline": {"embedding_model": None, "reranker_model": None},
    "improved": {
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    },
}

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BEIR_ROOT = BACKEND_ROOT / "data" / "beir"
DEFAULT_INDEX_ROOT = BACKEND_ROOT / "data" / "eval_indexes"
DEFAULT_REPORT_ROOT = BACKEND_ROOT / "reports"


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=BACKEND_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def git_sha() -> str:
    """Short HEAD, suffixed ``-dirty`` when the worktree has changes.

    Without the suffix two runs of materially different code report the
    same commit, which reads as "the code did not change" -- the exact
    opposite of what a before/after comparison is claiming.
    """
    sha = _git("rev-parse", "--short", "HEAD") or "unknown"
    return f"{sha}-dirty" if _git("status", "--porcelain") else sha


def subset(dataset: BeirDataset, limit: int) -> BeirDataset:
    """Deterministically keep the first ``limit`` judged queries.

    For a dry run only. The corpus is left whole, so ranking difficulty
    is unchanged: shrinking the corpus too would make a dry run look
    far better than the real thing.
    """
    judged = [q for q in sorted(dataset.qrels) if any(dataset.qrels[q].values())]
    keep = judged[:limit]
    return BeirDataset(
        name=dataset.name,
        split=f"{dataset.split}[:{limit}]",
        corpus=dataset.corpus,
        queries={q: dataset.queries[q] for q in keep},
        qrels={q: dataset.qrels[q] for q in keep},
        dropped_empty_documents=dataset.dropped_empty_documents,
    )


def _run_tier2(report_root: Path, args, started: float) -> int:
    """Tier 2: the guards, measured against labelled cases. No API calls.

    Written to its own file rather than merged into the Tier 0
    snapshot, because the two measure different systems and a reader
    comparing retrieval snapshots should not find safety numbers
    silently sharing their provenance block.
    """
    results = run_tier2_safety()
    snapshot = {
        "tier": 2,
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "api_calls": 0,
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
        "guards": results,
    }
    target = report_root / "safety_results.json"
    atomic_write_json(target, snapshot)

    for guard, block in results.items():
        if guard == "api_calls":
            continue
        headline = ", ".join(
            f"{key}={block[key]}"
            for key in (
                "precision",
                "recall",
                "detection_recall",
                "f1",
                "false_positive_rate",
                "redaction_complete",
            )
            if block.get(key) is not None
        )
        print(f"  {guard:<18} {headline}", flush=True)
    print(f"\nwrote {target}  ({snapshot['wall_clock_seconds']}s, 0 API calls)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evals.run")
    parser.add_argument(
        "--tier",
        default="0",
        choices=["0", "2"],
        help="0 = retrieval ablation, 2 = safety guards (both cost 0 API calls)",
    )
    parser.add_argument(
        "--datasets",
        default=",".join(SUPPORTED),
        help=f"comma-separated subset of {SUPPORTED}",
    )
    parser.add_argument(
        "--configs", default=",".join(CONFIGS), help="comma-separated retrieval configs"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="dense index builds, to measure the reproducibility noise floor",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--profile",
        default="baseline",
        choices=sorted(PROFILES),
        help=(
            "which components to measure: 'baseline' is the offline "
            "hashing embedding + TF-IDF reranker, 'improved' is MiniLM + "
            "a cross-encoder. Recorded in the snapshot, because two "
            "snapshots are only comparable when they agree."
        ),
    )
    parser.add_argument(
        "--embedding-model", default=None, help="override the profile's embedding model"
    )
    parser.add_argument(
        "--reranker-model", default=None, help="override the profile's reranker model"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="dry run: only this many queries"
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="recompute metrics from stored runs; performs no retrieval",
    )
    parser.add_argument(
        "--download", action="store_true", help="download the corpora and exit"
    )
    parser.add_argument("--beir-root", type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_ROOT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    names = [n.strip() for n in args.datasets.split(",") if n.strip()]
    configs = tuple(c.strip() for c in args.configs.split(",") if c.strip())

    if args.download:
        for name in names:
            print(f"downloading {name} ...", flush=True)
            download(name, args.beir_root)
            print(
                f"  ready: {load(name, args.beir_root).profile()['n_documents']} docs"
            )
        return 0

    profile = PROFILES[args.profile]
    embedding_model = args.embedding_model or profile["embedding_model"]
    reranker_model = args.reranker_model or profile["reranker_model"]

    report_root = Path(args.out)
    runs_dir = report_root / "runs"
    started = time.perf_counter()
    if args.tier == "2":
        # Tier 2 uses no retrieval components, so naming an embedding model here
        # would attach irrelevant provenance to the safety numbers.
        print("tier 2: safety guards", flush=True)
    else:
        threads = (
            _use_all_cpu_threads() if (embedding_model or reranker_model) else None
        )
        print(
            f"profile={args.profile}  embedding={embedding_model or 'hashing'}  "
            f"reranker={reranker_model or 'tfidf'}"
            + (f"  torch_threads={threads}" if threads else ""),
            flush=True,
        )

    try:
        lock = ExclusiveLock(report_root).acquire()
    except LockHeldError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.tier == "2":
        try:
            return _run_tier2(report_root, args, started)
        finally:
            lock.release()

    try:
        results: dict[str, object] = {}
        for name in names:
            dataset = load(name, args.beir_root)
            if args.limit:
                dataset = subset(dataset, args.limit)
            print(f"\n{name} ({dataset.split})", flush=True)

            if args.rescore:
                scored = score_persisted_runs(runs_dir, dataset, len(dataset.corpus))
                # Carry forward what rescoring cannot recompute. Dropping it would
                # leave a snapshot that no longer says which components produced
                # the numbers, and nothing in the scores would reveal that.
                previous = read_json(report_root / "evaluation_results.json") or {}
                previous = previous.get("datasets", {}).get(name, {})
                results[name] = {
                    "dataset": dataset.profile(),
                    "aliases": alias_report(dataset.qrels),
                    "configs": scored,
                    "n_chunks": previous.get("n_chunks"),
                    "components": previous.get("components"),
                    "dense_index_builds": previous.get("dense_index_builds"),
                    "rescored_from_disk": True,
                }
                for config, metrics in scored.items():
                    print(f"    {config:<12} ndcg@10={metrics['ndcg@10']:.4f}")
            else:
                results[name] = run_dataset(
                    dataset,
                    index_root=args.index_root,
                    runs_dir=runs_dir,
                    configs=configs,
                    seed=args.seed,
                    repeats=args.repeats,
                    embedding_model=embedding_model,
                    reranker_model=reranker_model,
                    progress=lambda line: print(line, flush=True),
                )

        snapshot = {
            "tier": args.tier,
            "profile": args.profile,
            "embedding_model": embedding_model,
            "reranker_model": reranker_model,
            "git_sha": git_sha(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "seed": args.seed,
            "repeats": args.repeats,
            "limit": args.limit or None,
            "api_calls": 0,
            "wall_clock_seconds": round(time.perf_counter() - started, 1),
            "datasets": results,
        }
        target = report_root / "evaluation_results.json"
        atomic_write_json(target, snapshot)
        print(f"\nwrote {target}  ({snapshot['wall_clock_seconds']}s, 0 API calls)")
        return 0
    finally:
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
