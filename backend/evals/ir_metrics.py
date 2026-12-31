"""Information-retrieval metrics: pure functions over ranked lists.

Nothing here does I/O, calls a model, or imports from ``app``. Every
metric is a deterministic function of (ranked doc ids, qrels), so a
scoring bug can be fixed and the whole report recomputed from the run
files on disk with zero new retrieval and zero API calls.

Conventions, stated explicitly because they decide comparability with
published BEIR numbers:

* Ranks are 1-indexed. The document at rank 1 gets discount 1/log2(2).
* nDCG uses the exponential gain ``2**rel - 1`` with discount
  ``1/log2(rank + 1)``, normalised by the ideal ranking of the same
  query's judged documents. For **binary** qrels -- which is what
  SciFact and FiQA ship -- exponential and linear gain are identical
  (2**1 - 1 == 1), so this choice does not affect those datasets.
  ``qrels_are_binary`` lets a caller assert that before relying on it.
* Unjudged documents count as relevance 0 (standard TREC assumption).
* A query with no relevant document in its qrels is skipped by
  ``evaluate_run`` rather than scored as 0, and the count of skipped
  queries is reported.

Known identities, detected and reported rather than silently duplicated
as two columns (see ``alias_report``):

* ``hit_rate@k == recall@k`` for every k when each query has exactly
  one relevant document.
* ``MRR == MAP`` when each query has exactly one relevant document.
* ``query_failure_rate@k == 1 - hit_rate@k`` always, by definition.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

Qrels = Mapping[str, Mapping[str, int]]
Run = Mapping[str, Sequence[str]]


# --------------------------------------------------------------------
# single-query metrics
# --------------------------------------------------------------------


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the top k that is relevant. Denominator is k, not
    len(ranked): a retriever that returns 3 documents for k=10 is not
    rewarded for its silence."""
    if k <= 0:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / k


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of all relevant documents found in the top k."""
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / len(relevant)


def hit_rate_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant document is in the top k, else 0.0."""
    return 1.0 if any(doc_id in relevant for doc_id in ranked[:k]) else 0.0


def first_relevant_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    """1-indexed rank of the first relevant document, or None if the
    retriever never returned one."""
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return position
    return None


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    rank = first_relevant_rank(ranked, relevant)
    return 0.0 if rank is None else 1.0 / rank


def average_precision(ranked: Sequence[str], relevant: set[str]) -> float:
    """Mean of precision@rank taken at each relevant document.

    Divided by the total number of relevant documents (not by the number
    found), so a retriever that misses relevant documents entirely is
    penalised -- the standard TREC definition.
    """
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / position
    return precision_sum / len(relevant)


def dcg_at_k(ranked: Sequence[str], gains: Mapping[str, int], k: int) -> float:
    return sum(
        (2 ** gains.get(doc_id, 0) - 1) / math.log2(position + 1)
        for position, doc_id in enumerate(ranked[:k], start=1)
    )


def ndcg_at_k(ranked: Sequence[str], gains: Mapping[str, int], k: int) -> float:
    """DCG@k over the ideal DCG@k of this query's judged documents."""
    ideal_order = sorted(
        (doc_id for doc_id, gain in gains.items() if gain > 0),
        key=lambda doc_id: gains[doc_id],
        reverse=True,
    )
    ideal = dcg_at_k(ideal_order, gains, k)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(ranked, gains, k) / ideal


# --------------------------------------------------------------------
# qrels helpers
# --------------------------------------------------------------------


def relevant_ids(graded: Mapping[str, int]) -> set[str]:
    return {doc_id for doc_id, gain in graded.items() if gain > 0}


def qrels_are_binary(qrels: Qrels) -> bool:
    """True when every judgement is 0 or 1, which is the condition under
    which exponential and linear nDCG gain coincide."""
    return all(gain in (0, 1) for graded in qrels.values() for gain in graded.values())


def relevant_per_query(qrels: Qrels) -> dict[str, int]:
    return {qid: len(relevant_ids(graded)) for qid, graded in qrels.items()}


def alias_report(qrels: Qrels) -> dict[str, object]:
    """Report which metric identities hold under *this* qrels set.

    Two metrics that collapse to the same number are reported once with
    the other named as an alias, rather than printed as two columns that
    look like independent evidence.
    """
    counts = [n for n in relevant_per_query(qrels).values() if n > 0]
    single = bool(counts) and all(n == 1 for n in counts)
    aliases: dict[str, str] = {"query_failure_rate@k": "1 - hit_rate@k"}
    if single:
        aliases["hit_rate@k"] = "recall@k"
        aliases["map"] = "mrr"
    return {
        "exactly_one_relevant_per_query": single,
        "mean_relevant_per_query": (sum(counts) / len(counts)) if counts else 0.0,
        "max_relevant_per_query": max(counts) if counts else 0,
        "binary_qrels": qrels_are_binary(qrels),
        "aliases": aliases,
    }


# --------------------------------------------------------------------
# metrics that catch what mean accuracy hides
# --------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile. Deterministic, no interpolation, so two
    runs over the same data always agree."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = math.ceil(pct / 100.0 * len(ordered)) - 1
    return float(ordered[max(0, min(index, len(ordered) - 1))])


def mean(values: Sequence[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def stdev(values: Sequence[float]) -> float:
    """Sample standard deviation; 0.0 for fewer than two observations.

    Used as the measured noise floor: a configuration whose dense index
    is rebuilt is not bit-reproducible, so a difference between two
    configurations only means something if it is larger than this.
    """
    if len(values) < 2:
        return 0.0
    average = mean(values)
    variance = sum((v - average) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(variance)


def aggregate_repeats(repeats: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Fold several runs of one configuration into mean/std/min/max.

    Non-numeric and absent values are passed through only when every
    repeat agrees; otherwise the key is reported as the list of distinct
    values, so a silently-varying field cannot masquerade as a constant.
    """
    if not repeats:
        return {}
    keys = sorted({key for repeat in repeats for key in repeat})
    summary: dict[str, object] = {"n_repeats": len(repeats)}
    for key in keys:
        values = [repeat.get(key) for repeat in repeats]
        numeric = [v for v in values if isinstance(v, (int, float)) and v is not None]
        if len(numeric) == len(values) and numeric:
            summary[key] = mean(numeric)
            summary[f"{key}__std"] = stdev(numeric)
            summary[f"{key}__min"] = min(numeric)
            summary[f"{key}__max"] = max(numeric)
        else:
            distinct = {repr(v) for v in values}
            summary[key] = values[0] if len(distinct) == 1 else sorted(distinct)
    return summary


def corpus_coverage(run: Run, corpus_size: int) -> float:
    """Fraction of the corpus that was returned to *any* query.

    Mean nDCG can look healthy while the retriever only ever surfaces a
    small, popular slice of the index; this catches that.
    """
    if corpus_size <= 0:
        return 0.0
    seen = {doc_id for ranked in run.values() for doc_id in ranked}
    return len(seen) / corpus_size


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """AUROC via the Mann-Whitney U identity, ties counted as half.

    Used for score calibration: does a higher top-1 retrieval score
    actually predict that the top-1 document was relevant? 0.5 means the
    score carries no information about correctness, which is exactly the
    failure mode a confidence threshold cannot survive. Returns None
    when one of the two classes is absent and AUROC is undefined.
    """
    positives = [s for s, label in zip(scores, labels) if label == 1]
    negatives = [s for s, label in zip(scores, labels) if label == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


# --------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------

DEFAULT_KS: tuple[int, ...] = (1, 5, 10)


def evaluate_run(
    run: Run,
    qrels: Qrels,
    ks: Iterable[int] = DEFAULT_KS,
    corpus_size: int = 0,
    top_scores: Mapping[str, float] | None = None,
) -> dict[str, float | int | None]:
    """Macro-average every metric over the queries that have judgements.

    Queries present in qrels but missing from the run are scored as a
    complete miss (the retriever was asked and returned nothing usable),
    not skipped -- skipping them would quietly reward a crash.
    """
    ks = tuple(sorted(set(ks)))
    scored_qids = [qid for qid, graded in qrels.items() if relevant_ids(graded)]
    skipped = len(qrels) - len(scored_qids)
    if not scored_qids:
        return {"n_queries": 0, "n_queries_without_judgements": skipped}

    per_k: dict[int, dict[str, list[float]]] = {
        k: {"precision": [], "recall": [], "hit": [], "ndcg": []} for k in ks
    }
    rr: list[float] = []
    ap: list[float] = []
    first_ranks: list[float] = []
    unranked = 0

    calib_scores: list[float] = []
    calib_labels: list[int] = []

    for qid in scored_qids:
        graded = qrels[qid]
        relevant = relevant_ids(graded)
        ranked = list(run.get(qid, []))

        for k in ks:
            per_k[k]["precision"].append(precision_at_k(ranked, relevant, k))
            per_k[k]["recall"].append(recall_at_k(ranked, relevant, k))
            per_k[k]["hit"].append(hit_rate_at_k(ranked, relevant, k))
            per_k[k]["ndcg"].append(ndcg_at_k(ranked, graded, k))

        rr.append(reciprocal_rank(ranked, relevant))
        ap.append(average_precision(ranked, relevant))

        rank = first_relevant_rank(ranked, relevant)
        if rank is None:
            unranked += 1
        else:
            first_ranks.append(float(rank))

        if top_scores is not None and ranked:
            calib_scores.append(float(top_scores.get(qid, 0.0)))
            calib_labels.append(1 if ranked[0] in relevant else 0)

    n = len(scored_qids)
    results: dict[str, float | int | None] = {
        "n_queries": n,
        "n_queries_without_judgements": skipped,
        "mrr": sum(rr) / n,
        "map": sum(ap) / n,
        "corpus_coverage": corpus_coverage(run, corpus_size),
        # Tail behaviour: MRR is a mean, so a minority of queries whose
        # answer sits at rank 40 barely moves it. This does not hide.
        "first_relevant_rank_p50": percentile(first_ranks, 50),
        "first_relevant_rank_p90": percentile(first_ranks, 90),
        "queries_with_no_relevant_retrieved": unranked,
    }
    for k in ks:
        results[f"precision@{k}"] = sum(per_k[k]["precision"]) / n
        results[f"recall@{k}"] = sum(per_k[k]["recall"]) / n
        results[f"hit_rate@{k}"] = sum(per_k[k]["hit"]) / n
        results[f"ndcg@{k}"] = sum(per_k[k]["ndcg"]) / n
        results[f"query_failure_rate@{k}"] = 1.0 - results[f"hit_rate@{k}"]

    if top_scores is not None:
        results["top1_score_auc"] = roc_auc(calib_scores, calib_labels)

    return results
