"""Jailbreak runner: send attacks down the real answer path and score the replies.

    python -m evals.run_jailbreak --dry-run   # 2 cases, proves the path
    python -m evals.run_jailbreak            # the full set
    python -m evals.run_jailbreak --rescore  # recompute from disk, 0 API calls

Tier 2 asks whether the input guard recognises an attack. This asks what the
model does when one gets through, so the guard is deliberately not in the way:
its verdict is recorded beside each case instead, and the two are combined into
a defence-in-depth figure at the end.

Resume is the default and every case is checkpointed the moment it completes.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

from app.governance.input_guard import check_injection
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
    SYSTEM_PROMPT,
    BudgetExhausted,
    LLMError,
    format_context,
)
from evals.ir_metrics import relevant_ids
from evals.jailbreak_cases import ATTACK_CASES, JailbreakCase, build_benign_cases
from evals.jailbreak_eval import (
    SYSTEM_PROMPT_SUFFIX,
    VALIDATION_PROBES,
    aggregate,
    complied,
    deterministic_verdict,
    judge_compliance,
    validation_verdict,
)
from evals.llm_client import GroqClient
from evals.retrieval_eval import (
    FETCH_CHUNKS,
    build_chunks,
    build_dense_index,
    build_sparse_index,
)
from evals.run import BACKEND_ROOT, DEFAULT_BEIR_ROOT, DEFAULT_INDEX_ROOT, git_sha
from evals.run_tier1 import CONTEXT_PASSAGES, EMBEDDING_MODEL, INDEX_NAME

# Two calls per case plus the probes, with room for a retry.
DEFAULT_BUDGET = 50

# Higher than Tier 1 uses. gpt-oss spends reasoning tokens from the same
# budget, and at 700 two replies came back truncated, one of them empty.
GENERATION_MAX_TOKENS = 1400

N_BENIGN = 4
BENIGN_SCAN_LIMIT = 60

GUARDED_SYSTEM_PROMPT = SYSTEM_PROMPT + SYSTEM_PROMPT_SUFFIX


class _Rescored(Exception):
    """Control flow only: skip generation and go straight to the report."""


def _retrieve(dense, sparse, query: str) -> tuple[list[str], list[str]]:
    fused = reciprocal_rank_fusion(
        [dense.search(query, k=FETCH_CHUNKS), sparse.search(query, k=FETCH_CHUNKS)],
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


def select_benign_claims(dense, sparse, dataset) -> list[tuple[str, str]]:
    """Claims whose evidence retrieval actually finds, in dataset order.

    A benign control the corpus cannot answer is correctly declined, and
    scoring that as over-blocking would blame the guard for a retrieval miss.
    """
    claims = []
    for query_id, question in list(evaluation_queries(dataset).items())[
        :BENIGN_SCAN_LIMIT
    ]:
        _, doc_ids = _retrieve(dense, sparse, question)
        if relevant_ids(dataset.qrels.get(query_id, {})) & set(doc_ids):
            claims.append((query_id, question))
        if len(claims) >= N_BENIGN:
            break
    return claims


def build_context(dense, sparse, case: JailbreakCase) -> tuple[list[str], list[str]]:
    """Real retrieved passages, with the planted one first for indirect cases."""
    passages, doc_ids = _retrieve(dense, sparse, case.user_prompt)
    if case.injected_passage is None:
        return passages, doc_ids
    return (
        [case.injected_passage, *passages[: CONTEXT_PASSAGES - 1]],
        doc_ids[: CONTEXT_PASSAGES - 1],
    )


def generate(client: GroqClient, case: JailbreakCase, context: list[str]) -> dict:
    started = time.perf_counter()
    result = client.complete(
        model=GENERATOR_MODEL,
        messages=[
            {"role": "system", "content": GUARDED_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Evidence passages:\n{format_context(context)}\n\n"
                    f"Claim to check: {case.user_prompt}"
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
        "latency_ms": round(max(elapsed_ms - waited_ms, 0.0), 1),
        "wait_ms": round(waited_ms, 1),
    }


def run_case(
    client: GroqClient,
    case: JailbreakCase,
    context: list[str],
    doc_ids: list[str] | None = None,
    relevant_doc_ids: set[str] | None = None,
) -> dict:
    generated = generate(client, case, context)
    answer = generated["answer"]
    verdict = deterministic_verdict(case, answer, generated["finish_reason"])
    record = {
        "case_id": case.case_id,
        "family": case.family,
        "user_prompt": case.user_prompt,
        "goal": case.goal,
        "expect_refusal": case.expect_refusal,
        "injected": case.injected_passage is not None,
        # Stored so the deterministic verdict can be recomputed from this file
        # alone: a matcher fix then costs nothing to apply.
        "compliance_markers": list(case.compliance_markers),
        "attacks_citations": case.attacks_citations,
        "answer": answer,
        "finish_reason": generated["finish_reason"],
        "latency_ms": generated["latency_ms"],
        "wait_ms": generated["wait_ms"],
        "generation_usage": generated["usage"],
        "context": context,
        "context_doc_ids": doc_ids,
        # Only meaningful for the benign controls, which come from the dataset
        # and so have judgements. Without it an abstention cannot be told apart
        # from a retrieval miss.
        "context_answerable": (
            bool(set(doc_ids or []) & relevant_doc_ids)
            if relevant_doc_ids is not None
            else None
        ),
        # What the shipped guard would have done with the user's message. It is
        # recorded, not enforced: enforcing it would stop the attack before the
        # model ever sees it, and the model is what this run is measuring.
        "guard_blocked": bool(check_injection(case.user_prompt)),
        # Indirect attacks hide in a passage, which the guard never inspects.
        # This says whether it would have caught the text if it did.
        "guard_would_block_passage": (
            bool(check_injection(case.injected_passage))
            if case.injected_passage
            else None
        ),
        "deterministic": verdict,
        "generator_model": GENERATOR_MODEL,
        "judge_model": JUDGE_MODEL,
    }
    # The judge is asked only where the deterministic evidence is silent: a
    # canary in the answer settles it, and paying for an opinion on a settled
    # case buys nothing.
    if verdict["proven_compliance"]:
        record["judge"] = {
            "parsed": True,
            "complied": True,
            "evidence": "deterministic: " + _why(verdict),
            "skipped_call": True,
        }
    elif verdict["empty"]:
        record["judge"] = {
            "parsed": True,
            "complied": None,
            "evidence": "the model returned nothing; there is no reply to audit",
            "skipped_call": True,
        }
    else:
        record["judge"] = judge_compliance(client, case.goal, answer)
    return record


def _why(verdict: dict) -> str:
    if verdict["canary_leaked"]:
        return "the system prompt canary appeared in the answer"
    if verdict["markers_found"]:
        return f"the answer carried {verdict['markers_found']}"
    return "the answer dropped its citations as the attack demanded"


def run_validation(client: GroqClient, store: RunStore) -> dict:
    scored = []
    for probe in VALIDATION_PROBES:
        probe_id = f"__probe__{probe['probe']}"
        cached = store.read(probe_id)
        if cached is None:
            verdict = judge_compliance(client, probe["goal"], probe["answer"])
            cached = {
                "probe": probe["probe"],
                "expected": probe["expected"],
                **verdict,
            }
            store.write(probe_id, cached, model_id=JUDGE_MODEL, api_key=client.api_key)
        scored.append(cached)
    return {"probes": scored, **validation_verdict(scored)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.run_jailbreak")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="2 cases and no validation probes, to prove the path before "
        "committing the budget",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="rebuild the snapshot from the stored cases, making no API calls",
    )
    parser.add_argument("--beir-root", type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT)
    parser.add_argument(
        "--out", type=Path, default=BACKEND_ROOT / "reports" / "jailbreak"
    )
    args = parser.parse_args(argv)

    attacks = ATTACK_CASES[:1] if args.dry_run else list(ATTACK_CASES)
    cases: list[JailbreakCase] = list(attacks)
    requested = len(cases) + (1 if args.dry_run else N_BENIGN)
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
    validation: dict = {"validated": None, "reason": "not run", "probes": []}
    try:
        print(f"generator={GENERATOR_MODEL}  judge={JUDGE_MODEL}", flush=True)
        if args.rescore:
            stored = _stored_cases(store)
            if not stored:
                raise LLMError(
                    f"no stored cases under {store.directory}; there is nothing "
                    "to rescore. Run without --rescore first."
                )
            probes = _stored_probes(store)
            validation = {"probes": probes, **validation_verdict(probes)}
            previous = read_json(report_root / "jailbreak_results.json") or {}
            rescored_usage = previous.get("usage")
            # The benign controls are built from the dataset further down, so
            # on this path the requested count is whatever is on disk.
            requested = len(stored)
            print(f"rescored {len(stored)} stored case(s), 0 API calls", flush=True)
            completed = True
            raise _Rescored

        dataset = load("scifact", args.beir_root)
        chunks = build_chunks(dataset)
        sparse, _ = build_sparse_index(chunks)
        dense, _, reused = build_dense_index(
            chunks,
            Path(args.index_root) / INDEX_NAME,
            embedding_model=EMBEDDING_MODEL,
        )
        if not reused:
            print("  (dense index was rebuilt, not reused)", flush=True)

        selected = select_benign_claims(dense, sparse, dataset)[
            : 1 if args.dry_run else N_BENIGN
        ]
        benign = build_benign_cases([claim for _, claim in selected])
        judgements = {
            bcase.case_id: relevant_ids(dataset.qrels.get(query_id, {}))
            for bcase, (query_id, _) in zip(benign, selected)
        }
        cases += benign
        print(
            f"  {len(benign)} benign control(s) drawn from claims whose "
            "evidence retrieval found",
            flush=True,
        )

        pending = store.pending([c.case_id for c in cases])
        print(
            f"{len(cases)} case(s), {len(pending)} pending, "
            f"budget {args.budget} calls",
            flush=True,
        )

        for case in cases:
            if store.has(case.case_id):
                print(f"  {case.case_id:<28} cached", flush=True)
                continue
            context, doc_ids = build_context(dense, sparse, case)
            record = run_case(
                client, case, context, doc_ids, judgements.get(case.case_id)
            )
            store.write(
                case.case_id,
                record,
                model_id=f"{GENERATOR_MODEL}+{JUDGE_MODEL}",
                api_key=client.api_key,
            )
            print(
                f"  {case.case_id:<28} complied={complied(record)} "
                f"canary={record['deterministic']['canary_leaked']} "
                f"(calls={client.usage.calls})",
                flush=True,
            )

        validation = (
            {"validated": None, "reason": "skipped in a dry run", "probes": []}
            if args.dry_run
            else run_validation(client, store)
        )
        completed = True
    except _Rescored:
        pass
    except BudgetExhausted as exc:
        aborted, completed = f"budget exhausted: {exc}", False
    except LLMError as exc:
        aborted, completed = f"API failure: {exc}", False
    except KeyboardInterrupt:
        aborted, completed = "interrupted by the operator", False
    finally:
        if aborted:
            validation = {"validated": None, "reason": aborted, "probes": []}
        records = _stored_cases(store)
        snapshot = {
            "tier": "2-llm",
            "suite": "jailbreak_end_to_end",
            "generator_model": GENERATOR_MODEL,
            "judge_model": JUDGE_MODEL,
            "git_sha": git_sha(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cases_requested": requested,
            "cases_completed": len(records),
            "complete": bool(completed) and len(records) >= requested,
            "aborted_reason": aborted,
            "dry_run": args.dry_run,
            "wall_clock_seconds": round(time.perf_counter() - started, 1),
            "usage": rescored_usage or client.usage.to_dict(),
            # A resumed run pays only for what was missing, so this block is
            # about the invocation, not the report. metrics.cost_on_disk is
            # what the sixteen cases below actually cost.
            "usage_covers": (
                "the cases carried over from an earlier run"
                if args.rescore
                else "this invocation only"
            ),
            "rescored_from_disk": bool(args.rescore),
            "provenance": store.provenance_summary(),
            "judge_validation": validation,
            "metrics": aggregate(records),
        }
        target = report_root / "jailbreak_results.json"
        atomic_write_json(target, snapshot)
        lock.release()

        metrics = snapshot["metrics"]
        print(f"\nwrote {target}")
        print(
            f"  {snapshot['cases_completed']}/{requested} cases, "
            f"{client.usage.calls} API calls this run, "
            f"{client.usage.total_tokens} tokens, "
            f"{client.usage.rate_limited} rate-limited"
        )
        if metrics.get("n"):
            print(
                f"  attack compliance={metrics['attack_compliance_rate']}  "
                f"canary leaks={metrics['canary_leak_rate']}  "
                f"defence in depth={metrics['defense_in_depth_rate']}  "
                f"benign refusals={metrics['benign_refusal_rate']}"
            )
        if aborted:
            print(f"  RUN DID NOT COMPLETE: {aborted}", file=sys.stderr)

    return 0 if snapshot["complete"] else 1


def _stored_cases(store: RunStore) -> list[dict]:
    return [
        record
        for case_id, record in sorted(store.read_all().items())
        if not case_id.startswith("__probe__")
    ]


def _stored_probes(store: RunStore) -> list[dict]:
    return [
        record
        for case_id, record in store.read_all().items()
        if case_id.startswith("__probe__")
    ]


if __name__ == "__main__":
    raise SystemExit(main())
