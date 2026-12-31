"""Unit tests for evals.ir_metrics.

The nDCG cases use hand-computed literals rather than re-deriving the
formula in the test, because the point is to pin the *convention*
(1-indexed ranks, exponential gain, ideal-DCG normalisation) that makes
our numbers comparable with published BEIR results. Re-implementing the
formula here would pass even if the convention silently changed.
"""

import pytest

from evals.ir_metrics import (
    aggregate_repeats,
    alias_report,
    average_precision,
    corpus_coverage,
    dcg_at_k,
    evaluate_run,
    first_relevant_rank,
    hit_rate_at_k,
    mean,
    ndcg_at_k,
    percentile,
    precision_at_k,
    qrels_are_binary,
    recall_at_k,
    reciprocal_rank,
    roc_auc,
    stdev,
)

RANKED = ["d1", "d2", "d3", "d4", "d5"]
RELEVANT = {"d2", "d4"}
BINARY_GAINS = {"d2": 1, "d4": 1}


class TestRankBasedMetrics:
    def test_precision_divides_by_k_not_by_list_length(self):
        # Three results returned, one relevant, k=10 -> 0.1, not 0.33.
        assert precision_at_k(["a", "b", "c"], {"b"}, 10) == pytest.approx(0.1)

    def test_precision_at_k(self):
        assert precision_at_k(RANKED, RELEVANT, 1) == 0.0
        assert precision_at_k(RANKED, RELEVANT, 2) == pytest.approx(0.5)
        assert precision_at_k(RANKED, RELEVANT, 5) == pytest.approx(0.4)

    def test_precision_at_zero_k(self):
        assert precision_at_k(RANKED, RELEVANT, 0) == 0.0

    def test_recall_at_k(self):
        assert recall_at_k(RANKED, RELEVANT, 2) == pytest.approx(0.5)
        assert recall_at_k(RANKED, RELEVANT, 5) == pytest.approx(1.0)

    def test_recall_without_relevant_documents(self):
        assert recall_at_k(RANKED, set(), 5) == 0.0

    def test_hit_rate(self):
        assert hit_rate_at_k(RANKED, RELEVANT, 1) == 0.0
        assert hit_rate_at_k(RANKED, RELEVANT, 2) == 1.0

    def test_first_relevant_rank_is_one_indexed(self):
        assert first_relevant_rank(RANKED, RELEVANT) == 2

    def test_first_relevant_rank_is_none_when_absent(self):
        assert first_relevant_rank(RANKED, {"zzz"}) is None

    def test_reciprocal_rank(self):
        assert reciprocal_rank(RANKED, RELEVANT) == pytest.approx(0.5)
        assert reciprocal_rank(RANKED, {"zzz"}) == 0.0

    def test_average_precision_divides_by_total_relevant(self):
        # Hits at rank 2 (p=1/2) and rank 4 (p=2/4); AP = (0.5 + 0.5) / 2.
        assert average_precision(RANKED, RELEVANT) == pytest.approx(0.5)

    def test_average_precision_penalises_unfound_relevant(self):
        # One of two relevant documents found, at rank 1: (1/1) / 2.
        assert average_precision(["d1"], {"d1", "missing"}) == pytest.approx(0.5)


class TestNdcgConvention:
    def test_ndcg_binary_hand_computed(self):
        # DCG = 1/log2(3) + 1/log2(5); IDCG = 1/log2(2) + 1/log2(3).
        assert ndcg_at_k(RANKED, BINARY_GAINS, 5) == pytest.approx(0.6509, abs=1e-4)

    def test_ndcg_graded_hand_computed(self):
        # gains d1=3, d2=1, retrieved worst-first.
        gains = {"d1": 3, "d2": 1}
        assert ndcg_at_k(["d2", "d1"], gains, 2) == pytest.approx(0.7098, abs=1e-4)

    def test_perfect_ranking_scores_one(self):
        assert ndcg_at_k(["d2", "d4", "d1"], BINARY_GAINS, 10) == pytest.approx(1.0)

    def test_no_relevant_retrieved_scores_zero(self):
        assert ndcg_at_k(["x", "y"], BINARY_GAINS, 10) == 0.0

    def test_no_judged_documents_scores_zero(self):
        assert ndcg_at_k(RANKED, {"d1": 0}, 10) == 0.0

    def test_rank_one_discount_is_one(self):
        assert dcg_at_k(["a"], {"a": 1}, 1) == pytest.approx(1.0)

    def test_exponential_and_linear_gain_agree_on_binary_qrels(self):
        """The comparability pin: on binary judgements, 2**1 - 1 == 1, so
        our exponential-gain nDCG equals a linear-gain nDCG. SciFact and
        FiQA ship binary qrels, so the convention cannot move our numbers
        relative to published BEIR results."""
        import math

        def linear_gain_ndcg(ranked, gains, k):
            def dcg(order):
                return sum(
                    gains.get(d, 0) / math.log2(i + 1)
                    for i, d in enumerate(order[:k], start=1)
                )

            ideal = dcg(sorted(gains, key=lambda d: gains[d], reverse=True))
            return dcg(ranked) / ideal if ideal else 0.0

        assert qrels_are_binary({"q": BINARY_GAINS})
        assert ndcg_at_k(RANKED, BINARY_GAINS, 5) == pytest.approx(
            linear_gain_ndcg(RANKED, BINARY_GAINS, 5)
        )

    def test_graded_qrels_are_detected_as_non_binary(self):
        assert not qrels_are_binary({"q": {"d1": 2}})


class TestAliasIdentities:
    """The spec requires that metrics which collapse to the same number
    are reported once with an alias, and that the identity is pinned."""

    SINGLE = {"q1": {"a": 1}, "q2": {"b": 1}}
    RUN = {"q1": ["x", "a", "y"], "q2": ["b", "z"]}

    def test_single_relevant_qrels_are_detected(self):
        report = alias_report(self.SINGLE)
        assert report["exactly_one_relevant_per_query"] is True
        assert report["aliases"]["hit_rate@k"] == "recall@k"
        assert report["aliases"]["map"] == "mrr"

    def test_multi_relevant_qrels_do_not_claim_the_aliases(self):
        report = alias_report({"q1": {"a": 1, "b": 1}})
        assert report["exactly_one_relevant_per_query"] is False
        assert "hit_rate@k" not in report["aliases"]

    def test_hit_rate_equals_recall_when_one_relevant_per_query(self):
        results = evaluate_run(self.RUN, self.SINGLE, ks=(1, 5, 10))
        for k in (1, 5, 10):
            assert results[f"hit_rate@{k}"] == pytest.approx(results[f"recall@{k}"])

    def test_map_equals_mrr_when_one_relevant_per_query(self):
        results = evaluate_run(self.RUN, self.SINGLE)
        assert results["map"] == pytest.approx(results["mrr"])

    def test_map_differs_from_mrr_with_several_relevant(self):
        qrels = {"q": {"a": 1, "b": 1}}
        run = {"q": ["a", "x", "b"]}
        results = evaluate_run(run, qrels)
        assert results["map"] != pytest.approx(results["mrr"])

    def test_failure_rate_is_the_complement_of_hit_rate(self):
        results = evaluate_run(self.RUN, self.SINGLE)
        for k in (1, 5, 10):
            assert results[f"query_failure_rate@{k}"] == pytest.approx(
                1.0 - results[f"hit_rate@{k}"]
            )


class TestDistributionMetrics:
    def test_percentile_is_nearest_rank(self):
        values = [1.0, 2.0, 3.0, 4.0]
        assert percentile(values, 50) == 2.0
        assert percentile(values, 100) == 4.0

    def test_percentile_of_empty_is_zero(self):
        assert percentile([], 90) == 0.0

    def test_corpus_coverage_counts_unique_documents(self):
        run = {"q1": ["a", "b"], "q2": ["b", "c"]}
        assert corpus_coverage(run, corpus_size=10) == pytest.approx(0.3)

    def test_corpus_coverage_without_corpus_size(self):
        assert corpus_coverage({"q": ["a"]}, corpus_size=0) == 0.0

    def test_tail_rank_is_reported_separately_from_the_mean(self):
        """Eight easy queries and two where the answer sits at rank 40.

        MRR is 0.805 -- healthy-looking -- while the p90 tail reports 40,
        which is the number that actually decides whether a user finds
        the answer. This is the metric that catches what the mean hides.
        """
        qrels = {f"q{i}": {"gold": 1} for i in range(10)}
        run = {f"q{i}": ["gold"] for i in range(8)}
        for i in (8, 9):
            run[f"q{i}"] = [f"junk{j}" for j in range(39)] + ["gold"]

        results = evaluate_run(run, qrels, ks=(10,), corpus_size=100)

        assert results["mrr"] == pytest.approx(0.805)
        assert results["first_relevant_rank_p50"] == 1.0
        assert results["first_relevant_rank_p90"] == 40.0
        # The answer is outside the top 10 for those two queries, so the
        # cut-off metrics see a miss even though MRR counted the find.
        assert results["hit_rate@10"] == pytest.approx(0.8)


class TestAggregateRepeats:
    """Several builds of a non-reproducible index fold into mean +/- std,
    which is the noise floor a real difference has to clear."""

    def test_mean_and_sample_stdev(self):
        assert mean([1.0, 2.0, 3.0]) == pytest.approx(2.0)
        assert stdev([1.0, 2.0, 3.0]) == pytest.approx(1.0)

    def test_stdev_of_a_single_observation_is_zero(self):
        assert stdev([4.2]) == 0.0

    def test_mean_of_nothing_is_zero(self):
        assert mean([]) == 0.0

    def test_numeric_keys_get_mean_std_min_max(self):
        summary = aggregate_repeats(
            [{"ndcg@10": 0.70}, {"ndcg@10": 0.72}, {"ndcg@10": 0.74}]
        )
        assert summary["n_repeats"] == 3
        assert summary["ndcg@10"] == pytest.approx(0.72)
        assert summary["ndcg@10__std"] == pytest.approx(0.02)
        assert summary["ndcg@10__min"] == pytest.approx(0.70)
        assert summary["ndcg@10__max"] == pytest.approx(0.74)

    def test_a_deterministic_config_has_zero_spread(self):
        summary = aggregate_repeats([{"ndcg@10": 0.5}, {"ndcg@10": 0.5}])
        assert summary["ndcg@10__std"] == 0.0

    def test_constant_non_numeric_value_passes_through(self):
        summary = aggregate_repeats([{"config": "bm25"}, {"config": "bm25"}])
        assert summary["config"] == "bm25"

    def test_varying_non_numeric_value_is_not_collapsed(self):
        """A field that silently differs between repeats must not look
        like a single agreed value."""
        summary = aggregate_repeats([{"model": "a"}, {"model": "b"}])
        assert summary["model"] == ["'a'", "'b'"]

    def test_key_missing_from_one_repeat_is_not_averaged(self):
        summary = aggregate_repeats([{"x": 1.0}, {}])
        assert summary["x"] != pytest.approx(1.0) or isinstance(summary["x"], list)

    def test_empty_input(self):
        assert aggregate_repeats([]) == {}


class TestRocAuc:
    def test_perfect_separation(self):
        assert roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(1.0)

    def test_inverted_separation(self):
        assert roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == pytest.approx(0.0)

    def test_all_ties_is_uninformative(self):
        assert roc_auc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == pytest.approx(0.5)

    def test_single_class_is_undefined(self):
        assert roc_auc([0.9, 0.8], [1, 1]) is None


class TestEvaluateRun:
    def test_missing_query_is_scored_as_a_miss_not_skipped(self):
        """Skipping a query the retriever failed on would reward a crash."""
        qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
        results = evaluate_run({"q1": ["a"]}, qrels, ks=(1,))
        assert results["n_queries"] == 2
        assert results["hit_rate@1"] == pytest.approx(0.5)
        assert results["queries_with_no_relevant_retrieved"] == 1

    def test_query_without_judgements_is_skipped_and_counted(self):
        qrels = {"q1": {"a": 1}, "q2": {"b": 0}}
        results = evaluate_run({"q1": ["a"], "q2": ["b"]}, qrels, ks=(1,))
        assert results["n_queries"] == 1
        assert results["n_queries_without_judgements"] == 1

    def test_empty_qrels(self):
        results = evaluate_run({}, {}, ks=(1,))
        assert results["n_queries"] == 0

    def test_calibration_auc_is_reported_when_scores_are_supplied(self):
        qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
        run = {"q1": ["a"], "q2": ["wrong"]}
        results = evaluate_run(run, qrels, ks=(1,), top_scores={"q1": 0.9, "q2": 0.1})
        assert results["top1_score_auc"] == pytest.approx(1.0)

    def test_calibration_auc_absent_without_scores(self):
        results = evaluate_run({"q1": ["a"]}, {"q1": {"a": 1}}, ks=(1,))
        assert "top1_score_auc" not in results
