"""Unit tests for evals.report.

The report is the document a reader trusts, so these tests pin the
properties that keep it honest: it refuses to render without a real
snapshot, it never silently turns build-to-build noise into a claimed
improvement, and a dry run is labelled as one.
"""

import json

import pytest

from evals.report import (
    ReportError,
    build_report,
    combined_sigma,
    components_caveats,
    corpus_sentence,
    fmt,
    lift_table,
    main,
    reproduce_command,
    verdict,
)


def with_components(components, dataset="scifact"):
    snap = snapshot()
    snap["datasets"][dataset]["components"] = components
    return snap


def snapshot(configs=None, limit=None, **overrides):
    configs = configs or {
        "random": {"ndcg@10": 0.01, "recall@10": 0.02},
        "bm25": {"ndcg@10": 0.60, "recall@10": 0.70},
        "rrf_rerank": {
            "ndcg@10": 0.62,
            "ndcg@10__std": 0.03,
            "recall@10": 0.71,
        },
    }
    base = {
        "git_sha": "abc1234",
        "python": "3.11.9",
        "seed": 0,
        "api_calls": 0,
        "wall_clock_seconds": 12.3,
        "limit": limit,
        "datasets": {
            "scifact": {
                "dataset": {
                    "n_documents": 5183,
                    "n_queries_with_qrels": 300,
                    "mean_relevant_per_query": 1.13,
                    "max_relevant_per_query": 5,
                    "mean_document_words": 214.6,
                    "dropped_empty_documents": 0,
                },
                "aliases": {
                    "binary_qrels": True,
                    "aliases": {"query_failure_rate@k": "1 - hit_rate@k"},
                },
                "n_chunks": 11164,
                "dense_index_builds": 3,
                "configs": configs,
            }
        },
    }
    base.update(overrides)
    return base


class TestFormatting:
    def test_plain_value_without_repeats(self):
        assert fmt({"x": 0.5}, "x") == "0.5000"

    def test_value_with_spread(self):
        assert fmt({"x": 0.5, "x__std": 0.01}, "x") == "0.5000 ±0.0100"

    def test_zero_spread_is_not_printed(self):
        assert fmt({"x": 0.5, "x__std": 0.0}, "x") == "0.5000"

    def test_missing_value(self):
        assert fmt({}, "x") == "n/a"

    def test_varying_non_numeric_value_is_flagged(self):
        assert fmt({"x": ["a", "b"]}, "x") == "varies"


class TestVerdict:
    def test_deterministic_difference_is_a_claim(self):
        assert verdict(0.05, 0.0) == "better"
        assert verdict(-0.05, 0.0) == "worse"

    def test_difference_inside_two_sigma_is_not_a_claim(self):
        assert verdict(0.01, 0.02) == "within noise"

    def test_difference_beyond_two_sigma_is_a_claim(self):
        assert verdict(0.10, 0.02) == "better"
        assert verdict(-0.10, 0.02) == "worse"

    def test_identical_values(self):
        assert verdict(0.0, 0.0) == "same"

    def test_combined_sigma_adds_in_quadrature(self):
        a = {"ndcg@10__std": 0.03}
        b = {"ndcg@10__std": 0.04}
        assert combined_sigma(a, b, "ndcg@10") == pytest.approx(0.05)


class TestLiftTable:
    def test_a_noisy_gain_is_not_sold_as_an_improvement(self):
        """+0.02 against a combined sigma of 0.03 must read as noise."""
        configs = {
            "bm25": {"ndcg@10": 0.60},
            "rrf_rerank": {"ndcg@10": 0.62, "ndcg@10__std": 0.03},
        }
        assert "within noise" in lift_table(configs)

    def test_a_real_loss_is_reported_as_a_loss(self):
        configs = {
            "bm25": {"ndcg@10": 0.60},
            "rrf_rerank": {"ndcg@10": 0.45, "ndcg@10__std": 0.01},
        }
        rendered = lift_table(configs)
        assert "-0.1500" in rendered
        assert "worse" in rendered

    def test_relative_change_is_shown(self):
        configs = {"bm25": {"ndcg@10": 0.50}, "dense": {"ndcg@10": 0.25}}
        assert "-50.0%" in lift_table(configs)

    def test_missing_baseline_is_stated_not_guessed(self):
        assert "No BM25 baseline" in lift_table({"dense": {"ndcg@10": 0.3}})

    def test_winning_on_recall_while_losing_on_ranking_shows_both(self):
        """The disagreement is the finding: more relevant documents
        found, worse order. Reporting one metric would hide half of it."""
        configs = {
            "bm25": {"ndcg@10": 0.4175, "recall@10": 0.4911},
            "rrf": {
                "ndcg@10": 0.3312,
                "ndcg@10__std": 0.0040,
                "recall@10": 0.5194,
                "recall@10__std": 0.0059,
            },
        }
        rendered = lift_table(configs)
        assert "Δ nDCG@10" in rendered and "Δ Recall@10" in rendered
        assert "-0.0863" in rendered  # ranking got worse
        assert "+0.0283" in rendered  # coverage got better
        assert rendered.count("worse") == 1
        assert rendered.count("better") == 1


class TestBuildReport:
    def test_includes_the_provenance_of_every_number(self):
        report = build_report(snapshot())
        assert "abc1234" in report
        assert "0 API calls" in report

    def test_includes_the_protocol_and_caveats(self):
        report = build_report(snapshot())
        assert "## Protocol" in report
        assert "## Caveats" in report
        assert "hashing-trick embedding" in report

    def test_dataset_profile_is_rendered(self):
        report = build_report(snapshot())
        assert "5,183" in report
        assert "11,164" in report

    def test_a_dry_run_is_labelled_as_one(self):
        report = build_report(snapshot(limit=20))
        assert "dry run limited to 20 queries" in report
        assert "must not be published" in report

    def test_a_full_run_carries_no_dry_run_warning(self):
        assert "dry run limited" not in build_report(snapshot())

    def test_published_reference_is_compared_not_adopted(self):
        report = build_report(snapshot())
        assert "published BEIR reference" in report
        assert "are not our results" in report

    def test_a_protocol_mismatch_is_announced(self):
        """A BM25 run far from the published figure means the protocol
        differs, and the report has to say so instead of implying
        comparability."""
        report = build_report(snapshot(configs={"bm25": {"ndcg@10": 0.20}}))
        assert "not** directly comparable" in report

    def test_empty_snapshot_is_refused(self):
        with pytest.raises(ReportError, match="no datasets"):
            build_report({"datasets": {}})


class TestComponentsCaveats:
    """A caveat that still calls the embedding a stand-in after the real
    model was wired in is not a caveat, it is a false statement."""

    def test_hashing_embedding_is_declared(self):
        text = components_caveats(
            with_components({"embedding_model": "hashing (offline stand-in)"})
        )
        assert "hashing-trick embedding" in text

    def test_real_embedding_drops_the_stand_in_caveat(self):
        text = components_caveats(
            with_components(
                {
                    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                    "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                }
            )
        )
        assert "hashing-trick embedding" not in text

    def test_unrecorded_components_are_treated_as_the_old_defaults(self):
        """A snapshot predating the components field ran the stand-ins,
        so silence must not read as "the real model was used"."""
        text = components_caveats(snapshot())
        assert "hashing-trick embedding" in text and "TF-IDF" in text

    def test_tfidf_reranker_is_declared(self):
        assert "TF-IDF" in components_caveats(
            with_components({"reranker_model": "tfidf"})
        )

    def test_cross_encoder_is_declared_as_measured_not_recommended(self):
        text = components_caveats(
            with_components(
                {
                    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                    "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                }
            )
        )
        assert "not the" in text and "recommended production default" in text

    def test_single_dataset_snapshot_says_so(self):
        assert "Only one benchmark" in components_caveats(snapshot())

    def test_fiqa_caveat_only_appears_when_fiqa_was_run(self):
        assert "38 documents with empty text" not in components_caveats(snapshot())
        both = snapshot()
        both["datasets"]["fiqa"] = both["datasets"]["scifact"]
        assert "38 documents with empty text" in components_caveats(both)


class TestCorpusSentence:
    def test_both_benchmarks_are_described_as_the_shipped_protocol(self):
        both = snapshot()
        both["datasets"]["fiqa"] = both["datasets"]["scifact"]
        assert "two public BEIR benchmarks" in corpus_sentence(both)

    def test_a_partial_run_is_named_as_partial(self):
        text = corpus_sentence(snapshot())
        assert "**scifact**" in text and "partial run" in text


class TestReproduceCommand:
    def test_names_the_profile_and_output_directory(self):
        snap = snapshot(profile="improved", repeats=2, tier=0)
        command = reproduce_command(snap, "improved")
        assert "--profile improved" in command
        assert "--repeats 2" in command
        assert "--out reports/improved" in command
        assert "--reports reports/improved" in command

    def test_a_dry_run_carries_its_limit(self):
        assert "--limit 20" in reproduce_command(snapshot(limit=20), None)

    def test_unlabelled_snapshot_omits_the_directory_flags(self):
        command = reproduce_command(snapshot(), None)
        assert "--out" not in command and "--reports" not in command


class TestMain:
    def test_refuses_to_render_without_a_snapshot(self, tmp_path):
        with pytest.raises(ReportError, match="missing or unreadable"):
            main(["--reports", str(tmp_path)])

    def test_writes_the_document(self, tmp_path):
        (tmp_path / "evaluation_results.json").write_text(
            json.dumps(snapshot()), encoding="utf-8"
        )
        assert main(["--reports", str(tmp_path)]) == 0
        assert "## Protocol" in (tmp_path / "EVALUATION.md").read_text(encoding="utf-8")
