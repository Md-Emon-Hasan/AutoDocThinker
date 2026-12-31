"""Tier 1 runner: generate, judge, checkpoint, report honestly.

    python -m evals.run_tier1 --dry-run        # 2 cases, proves the path
    python -m evals.run_tier1                  # the real 10

Resume is the default. Every case is written to disk the moment it
completes, so an interrupted run -- or an exhausted budget -- loses at
most the case in flight, and re-running picks up where it stopped
instead of paying for the finished ones again.

The run holds an exclusive lock on its output directory. Two runs
sharing a directory would interleave their checkpoints and spend the
same quota twice, and the second one would look like a resume.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

from app.retrieval.fusion import reciprocal_rank_fusion
from evals.checkpoint import (
    ExclusiveLock,
    LockHeldError,
    RunStore,
    atomic_write_json,
    read_json,
)
from evals.datasets import evaluation_queries, load
from evals.generation_eval import (
    GENERATOR_MODEL,
    JUDGE_MODEL,
    BudgetExhausted,
    Case,
    LLMError,
    aggregate,
    context_is_answerable,
    context_precision,
    context_precision_ceiling,
    context_recall,
    generate_answer,
    judge_faithfulness,
    judge_relevancy,
    validation_probes,
    validation_verdict,
)
from evals.ir_metrics import relevant_ids
from evals.llm_client import GroqClient
from evals.retrieval_eval import (
    FETCH_CHUNKS,
    build_chunks,
    build_dense_index,
    build_sparse_index,
)
from evals.run import BACKEND_ROOT, DEFAULT_BEIR_ROOT, DEFAULT_INDEX_ROOT, git_sha

CONTEXT_PASSAGES = 5
DEFAULT_CASES = 10
# Three calls per case (one generation, two judgements) plus the judge
# validation probes, with room for a retry or two. Deliberately a hard
# cap: the account allows 100 requests per model per window.
DEFAULT_BUDGET = 60


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_NAME = "scifact_all-minilm-l6-v2_b0"
# Share of cases where retrieval found nothing relevant. Both
# behaviours have to be exercised or neither can be measured: with
# only answerable cases nothing tests whether the system refuses to
# invent an answer, and with only unanswerable ones faithfulness is
# never scored at all. 30% is chosen before seeing any result and
# stated here so the split is part of the protocol, not of the
# findings.
UNANSWERABLE_SHARE = 0.3
SCAN_LIMIT = 120


class _Rescored(Exception):
    """Control flow only: skip generation and go straight to the report."""


def _retrieve(dense, sparse, question: str) -> tuple[list[str], list[str]]:
    fused = reciprocal_rank_fusion(
        [
            dense.search(question, k=FETCH_CHUNKS),
            sparse.search(question, k=FETCH_CHUNKS),
        ],
        FETCH_CHUNKS,
    )
    passages, doc_ids = [], []
    for chunk in fused:
        doc_id = chunk.metadata.get("doc_id")
        if doc_id in doc_ids:
            continue
        doc_ids.append(doc_id)
        passages.append(chunk.page_content)
        if len(passages) >= CONTEXT_PASSAGES:
            break
    return passages, doc_ids


def build_cases(dataset, index_root: Path, limit: int) -> list[Case]:
    """Retrieve context for a stratified sample of judged claims.

    The retrieval path is the one Tier 0 recommends -- RRF fusion over
    the MiniLM index, no reranker -- so Tier 1 grades the answers of
    the system that Tier 0 described rather than of a stand-in that
    scores a quarter as well.

    Cases are taken in dataset order within each stratum, never chosen
    by how the answer turned out.
    """
    chunks = build_chunks(dataset)
    sparse, _ = build_sparse_index(chunks)
    dense, _, reused = build_dense_index(
        chunks,
        Path(index_root) / INDEX_NAME,
        embedding_model=EMBEDDING_MODEL,
    )
    if not reused:
        print("  (dense index was rebuilt, not reused)", flush=True)

    want_unanswerable = max(1, round(limit * UNANSWERABLE_SHARE)) if limit > 2 else 0
    want_answerable = limit - want_unanswerable

    answerable: list[Case] = []
    unanswerable: list[Case] = []
    for query_id, question in list(evaluation_queries(dataset).items())[:SCAN_LIMIT]:
        if (
            len(answerable) >= want_answerable
            and len(unanswerable) >= want_unanswerable
        ):
            break
        passages, doc_ids = _retrieve(dense, sparse, question)
        case = Case(
            case_id=query_id,
            question=question,
            context=passages,
            context_doc_ids=doc_ids,
            relevant_doc_ids=relevant_ids(dataset.qrels.get(query_id, {})),
        )
        bucket = answerable if context_is_answerable(case) else unanswerable
        wanted = want_answerable if bucket is answerable else want_unanswerable
        if len(bucket) < wanted:
            bucket.append(case)

    selected = answerable + unanswerable
    print(
        f"  {len(answerable)} case(s) where retrieval found relevant evidence, "
        f"{len(unanswerable)} where it did not",
        flush=True,
    )
    if len(selected) < limit:
        print(
            f"  WARNING: only {len(selected)} of {limit} cases could be filled "
            f"from the first {SCAN_LIMIT} queries",
            flush=True,
        )
    return selected


def run_case(client: GroqClient, case: Case) -> dict:
    generated = generate_answer(client, case)
    answer = generated["answer"]
    return {
        "question": case.question,
        "answer": answer,
        "finish_reason": generated["finish_reason"],
        "latency_ms": generated["latency_ms"],
        "wait_ms": generated.get("wait_ms"),
        # Stored per case so the run's cost survives a rescore: a
        # snapshot whose usage block was rebuilt from zero would
        # report paid-for cases as free.
        "generation_usage": generated.get("usage"),
        "context": case.context,
        "context_doc_ids": case.context_doc_ids,
        "relevant_doc_ids": sorted(case.relevant_doc_ids),
        "context_precision": context_precision(case),
        "context_precision_ceiling": context_precision_ceiling(case),
        "context_recall": context_recall(case),
        "context_answerable": context_is_answerable(case),
        "faithfulness": judge_faithfulness(client, case, answer),
        "relevancy": judge_relevancy(client, case.question, answer),
        "generator_model": GENERATOR_MODEL,
        "judge_model": JUDGE_MODEL,
    }


def run_validation(client: GroqClient, cases: list[Case], store: RunStore) -> dict:
    """Grade planted answers whose correct score is known by construction."""
    scores = []
    for case in cases:
        for probe in validation_probes(case):
            probe_id = f"__probe__{case.case_id}__{probe['probe']}"
            cached = store.read(probe_id)
            if cached is None:
                verdict = judge_faithfulness(client, case, probe["answer"])
                cached = {
                    "probe": probe["probe"],
                    "expected": probe["expected_faithfulness"],
                    **verdict,
                }
                store.write(
                    probe_id,
                    cached,
                    model_id=JUDGE_MODEL,
                    api_key=client.api_key,
                )
            scores.append(cached)
    return {"probes": scores, **validation_verdict(scores)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.run_tier1")
    parser.add_argument("--cases", type=int, default=DEFAULT_CASES)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--validation-cases", type=int, default=2)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="2 cases and no validation probes, to prove the path before "
        "committing the budget",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="rebuild the snapshot from the stored cases, making no API "
        "calls; use this after a metric changes rather than paying for "
        "the generations again",
    )
    parser.add_argument("--beir-root", type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT)
    parser.add_argument("--out", type=Path, default=BACKEND_ROOT / "reports" / "tier1")
    args = parser.parse_args(argv)

    n_cases = 2 if args.dry_run else args.cases
    report_root = Path(args.out)
    store = RunStore(report_root / "cases")
    started = time.perf_counter()

    try:
        lock = ExclusiveLock(report_root).acquire()
    except LockHeldError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        client = GroqClient(budget=args.budget)
    except LLMError as exc:
        lock.release()
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    completed = aborted = rescored_usage = None
    try:
        print(f"generator={GENERATOR_MODEL}  judge={JUDGE_MODEL}", flush=True)
        if args.rescore:
            stored = {
                case_id: record
                for case_id, record in store.read_all().items()
                if not case_id.startswith("__probe__")
            }
            if not stored:
                raise LLMError(
                    f"no stored cases under {store.directory}; there is "
                    "nothing to rescore. Run without --rescore first."
                )
            probes = [
                record
                for case_id, record in store.read_all().items()
                if case_id.startswith("__probe__")
            ]
            validation = {"probes": probes, **validation_verdict(probes)}
            n_cases = len(stored)
            # Carry the original run's cost forward. Rescoring makes no
            # calls, but overwriting the usage block with zeros would
            # erase what the cases on disk actually cost -- and a report
            # claiming a free run would be false.
            previous = read_json(report_root / "tier1_results.json") or {}
            rescored_usage = previous.get("usage")
            print(f"rescored {n_cases} stored case(s), 0 API calls", flush=True)
            completed = True
            raise _Rescored

        dataset = load("scifact", args.beir_root)
        cases = build_cases(dataset, args.index_root, n_cases)

        pending = store.pending([c.case_id for c in cases])
        print(
            f"{len(cases)} case(s), {len(pending)} pending, "
            f"budget {args.budget} calls",
            flush=True,
        )

        for case in cases:
            if store.has(case.case_id):
                print(f"  {case.case_id:<10} cached", flush=True)
                continue
            record = run_case(client, case)
            store.write(
                case.case_id,
                record,
                model_id=f"{GENERATOR_MODEL}+{JUDGE_MODEL}",
                api_key=client.api_key,
            )
            faith = record["faithfulness"].get("faithfulness")
            rel = record["relevancy"].get("relevancy")
            print(
                f"  {case.case_id:<10} faithfulness={faith} relevancy={rel} "
                f"(calls={client.usage.calls})",
                flush=True,
            )

        validation = (
            {"validated": None, "reason": "skipped in a dry run", "probes": []}
            if args.dry_run
            else run_validation(client, cases[: args.validation_cases], store)
        )
        completed = True
    except _Rescored:
        pass
    except BudgetExhausted as exc:
        aborted = f"budget exhausted: {exc}"
        completed = False
        validation = {"validated": None, "reason": aborted, "probes": []}
    except LLMError as exc:
        aborted = f"API failure: {exc}"
        completed = False
        validation = {"validated": None, "reason": aborted, "probes": []}
    except KeyboardInterrupt:
        aborted = "interrupted by the operator"
        completed = False
        validation = {"validated": None, "reason": aborted, "probes": []}
    finally:
        records = [
            r
            for case_id, r in sorted(store.read_all().items())
            if not case_id.startswith("__probe__")
        ]
        snapshot = {
            "tier": 1,
            "generator_model": GENERATOR_MODEL,
            "judge_model": JUDGE_MODEL,
            "git_sha": git_sha(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cases_requested": n_cases,
            "cases_completed": len(records),
            "complete": bool(completed) and len(records) >= n_cases,
            "aborted_reason": aborted,
            "dry_run": args.dry_run,
            "wall_clock_seconds": round(time.perf_counter() - started, 1),
            # On a rescore this is the original run's cost, kept so a
            # report can never claim the cases were free.
            "usage": rescored_usage or client.usage.to_dict(),
            "rescored_from_disk": bool(args.rescore),
            "provenance": store.provenance_summary(),
            "judge_validation": validation,
            "metrics": aggregate(records),
        }
        target = report_root / "tier1_results.json"
        atomic_write_json(target, snapshot)
        lock.release()

        print(f"\nwrote {target}")
        print(
            f"  {snapshot['cases_completed']}/{n_cases} cases, "
            f"{client.usage.calls} API calls, "
            f"{client.usage.total_tokens} tokens, "
            f"{client.usage.rate_limited} rate-limited"
        )
        if aborted:
            print(f"  RUN DID NOT COMPLETE: {aborted}", file=sys.stderr)

    return 0 if snapshot["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
