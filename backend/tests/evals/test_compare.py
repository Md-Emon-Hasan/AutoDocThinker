"""Unit tests for evals.compare.

The comparison is where a reader decides whether to believe the
headline, so these pin the properties that keep it honest: a missing
snapshot is refused rather than filled in, a change inside the measured
noise is not sold as an improvement, and protocol differences that make
two columns incomparable are announced.
"""

import json

import pytest

from evals.compare import (
    ComparisonError,
    attribution_table,
    build_comparison,
    comparability_warnings,
    components_table,
    cost_table,
    datasets_in,
    fmt,
    load_snapshots,
    main,
    metric_of,
    noise_floor,
    provenance_table,
    stage_table,
    verdict,
)

CONFIGS = [("bm25", "BM25"), ("rrf_rerank", "RRF + rerank")]


def snapshot(
    bm25=0.60,
    rerank=0.40,
    rerank_std=0.0,
    depth=50,
    stemmer="porter",
    dataset="scifact",
    sha=None,
    latency=None,
    **top,
):
    bm25_metrics = {"ndcg@10": bm25, "recall@10": bm25}
    rerank_metrics = {
        "ndcg@10": rerank,
        "ndcg@10__std": rerank_std,
        "recall@10": rerank,
    }
    if latency is not None:
        rerank_metrics["latency_p95_ms"] = latency
    payload = {
        "git_sha": sha,
        "datasets": {
            dataset: {
                "dense_index_builds": 3,
                "components": {
                    "rerank_candidates": depth,
                    "stemmer": stemmer,
                },
                "configs": {
                    "bm25": bm25_metrics,
                    "rrf_rerank": rerank_metrics,
                },
            }
        },
    }
    payload.update(top)
    return payload


def write(root, label, payload):
    directory = root / label
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evaluation_results.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


class TestLoadSnapshots:
    def test_loads_each_label(self, tmp_path):
        write(tmp_path, "before", snapshot())
        write(tmp_path, "after", snapshot())
        loaded = load_snapshots(tmp_path, ["before", "after"])
        assert sorted(loaded) == ["after", "before"]

    def test_missing_snapshot_is_refused(self, tmp_path):
        write(tmp_path, "before", snapshot())
        with pytest.raises(ComparisonError, match="no snapshot for"):
            load_snapshots(tmp_path, ["before", "never_ran"])

    def test_refusal_names_every_missing_label(self, tmp_path):
        with pytest.raises(ComparisonError) as excinfo:
            load_snapshots(tmp_path, ["a", "b"])
        assert "'a'" in str(excinfo.value) and "'b'" in str(excinfo.value)


class TestDatasetSelection:
    def test_only_datasets_present_everywhere_are_compared(self, tmp_path):
        """A dataset measured in one snapshot but not another would make
        half a column, which reads as a result rather than a gap."""
        both = snapshot(dataset="scifact")
        one = snapshot(dataset="scifact")
        one["datasets"]["fiqa"] = one["datasets"]["scifact"]
        assert datasets_in({"a": both, "b": one}) == ["scifact"]

    def test_no_snapshots(self):
        assert datasets_in({}) == []


class TestVerdict:
    def test_change_within_two_sigma_is_noise(self):
        assert verdict(0.004, 0.003) == "noise"

    def test_change_beyond_two_sigma_is_a_claim(self):
        assert verdict(0.20, 0.003) == "better"
        assert verdict(-0.20, 0.003) == "worse"

    def test_deterministic_change_needs_no_sigma(self):
        assert verdict(0.05, 0.0) == "better"

    def test_no_change(self):
        assert verdict(0.0, 0.0) == "same"


class TestStageTable:
    def test_one_column_per_snapshot(self, tmp_path):
        snapshots = {"before": snapshot(bm25=0.4175), "after": snapshot(bm25=0.6870)}
        rendered = stage_table(
            snapshots, ["before", "after"], "scifact", "ndcg@10", CONFIGS
        )
        assert "0.4175" in rendered and "0.6870" in rendered
        assert "| before | after |" in rendered

    def test_spread_is_shown_when_measured(self):
        snapshots = {"a": snapshot(rerank=0.42, rerank_std=0.003)}
        rendered = stage_table(snapshots, ["a"], "scifact", "ndcg@10", CONFIGS)
        assert "0.4200 ±0.0030" in rendered

    def test_absent_configuration_renders_as_a_gap(self):
        bare = {"datasets": {"scifact": {"configs": {}}}}
        rendered = stage_table({"a": bare}, ["a"], "scifact", "ndcg@10", CONFIGS)
        assert "--" in rendered


class TestAttributionTable:
    def test_each_step_is_attributed_separately(self):
        snapshots = {
            "before": snapshot(bm25=0.4175),
            "baseline": snapshot(bm25=0.6870),
            "improved": snapshot(bm25=0.6870),
        }
        rendered = attribution_table(
            snapshots, ["before", "baseline", "improved"], "scifact", "ndcg@10", CONFIGS
        )
        assert "before → baseline" in rendered
        assert "baseline → improved" in rendered
        assert "+0.2695" in rendered  # the chunking/tokenizer step
        assert "+0.0000" in rendered  # the model step changed nothing for BM25

    def test_total_relative_change_is_reported(self):
        snapshots = {"a": snapshot(bm25=0.50), "b": snapshot(bm25=0.75)}
        rendered = attribution_table(
            snapshots, ["a", "b"], "scifact", "ndcg@10", CONFIGS
        )
        assert "+50.0%" in rendered

    def test_a_step_inside_the_noise_is_labelled_noise(self):
        snapshots = {
            "a": snapshot(rerank=0.4000, rerank_std=0.004),
            "b": snapshot(rerank=0.4030, rerank_std=0.004),
        }
        rendered = attribution_table(
            snapshots, ["a", "b"], "scifact", "ndcg@10", CONFIGS
        )
        assert "noise" in rendered

    def test_a_single_snapshot_cannot_attribute_anything(self):
        assert "At least two" in attribution_table(
            {"a": snapshot()}, ["a"], "scifact", "ndcg@10", CONFIGS
        )


class TestComparabilityWarnings:
    def test_differing_rerank_depth_is_announced(self):
        snapshots = {"before": snapshot(depth=150), "after": snapshot(depth=50)}
        warnings = comparability_warnings(snapshots, "scifact")
        assert any("pool depth differs" in w for w in warnings)

    def test_unrecorded_depth_is_announced(self):
        snapshots = {"old": snapshot(depth=None), "new": snapshot(depth=50)}
        warnings = comparability_warnings(snapshots, "scifact")
        assert any("not recorded" in w for w in warnings)

    def test_differing_stemmer_is_announced(self):
        snapshots = {"a": snapshot(stemmer="builtin"), "b": snapshot(stemmer="porter")}
        assert any(
            "stemmer differs" in w for w in comparability_warnings(snapshots, "scifact")
        )

    def test_identical_protocol_produces_no_warnings(self):
        snapshots = {"a": snapshot(), "b": snapshot()}
        assert comparability_warnings(snapshots, "scifact") == []


class TestNoiseFloor:
    def test_takes_the_largest_measured_spread(self):
        assert noise_floor(snapshot(rerank_std=0.0042), "scifact", "ndcg@10") == 0.0042

    def test_absent_when_nothing_was_repeated(self):
        assert noise_floor(snapshot(rerank_std=0.0), "scifact", "ndcg@10") == 0.0


class TestSharedCommit:
    def test_same_sha_with_differing_components_is_announced(self):
        """A working-tree change leaves both runs reporting one commit,
        which reads as "the code did not change" -- the opposite of what
        a before/after table claims."""
        snapshots = {
            "before": snapshot(sha="ec07db4", stemmer=None),
            "after": snapshot(sha="ec07db4", stemmer="porter"),
        }
        assert any(
            "does not identify these columns" in w
            for w in comparability_warnings(snapshots, "scifact")
        )

    def test_same_sha_and_same_components_is_not_announced(self):
        snapshots = {"a": snapshot(sha="ec07db4"), "b": snapshot(sha="ec07db4")}
        assert not any(
            "does not identify" in w
            for w in comparability_warnings(snapshots, "scifact")
        )

    def test_differing_shas_are_not_announced(self):
        snapshots = {
            "a": snapshot(sha="aaa1111", stemmer=None),
            "b": snapshot(sha="bbb2222"),
        }
        assert not any(
            "does not identify" in w
            for w in comparability_warnings(snapshots, "scifact")
        )


class TestComponentsTable:
    def test_lists_each_component_per_snapshot(self):
        snapshots = {"a": snapshot(stemmer="builtin"), "b": snapshot(stemmer="porter")}
        rendered = components_table(snapshots, ["a", "b"], "scifact")
        assert "`stemmer`" in rendered
        assert "builtin" in rendered and "porter" in rendered

    def test_cache_statistics_are_not_treated_as_a_component(self):
        """Hit counts describe a run, not the system under test, and
        would differ on every run without meaning anything."""
        snap = snapshot()
        snap["datasets"]["scifact"]["components"]["embedding_cache"] = {"hits": 7}
        assert "embedding_cache" not in components_table({"a": snap}, ["a"], "scifact")

    def test_absent_components_render_as_a_gap(self):
        bare = {"datasets": {"scifact": {"configs": {}}}}
        snapshots = {"old": bare, "new": snapshot()}
        rendered = components_table(snapshots, ["old", "new"], "scifact")
        assert "--" in rendered

    def test_no_components_anywhere(self):
        bare = {"datasets": {"scifact": {"configs": {}}}}
        assert "No components" in components_table({"a": bare}, ["a"], "scifact")


class TestCostTable:
    def test_latency_is_reported_beside_quality(self):
        """A configuration that wins on nDCG while costing two orders of
        magnitude more per query has not obviously won."""
        snapshots = {"a": snapshot(latency=138.5), "b": snapshot(latency=18010.3)}
        rendered = cost_table(snapshots, ["a", "b"], "scifact")
        assert "138.5" in rendered and "18,010.3" in rendered

    def test_unmeasured_latency_renders_as_a_gap(self):
        assert "--" in cost_table({"a": snapshot()}, ["a"], "scifact")


class TestProvenanceTable:
    def test_names_the_components_of_each_snapshot(self):
        snapshots = {
            "before": snapshot(sha="ec07db4", api_calls=0),
            "after": snapshot(sha="ec07db4", embedding_model="MiniLM", api_calls=0),
        }
        rendered = provenance_table(snapshots, ["before", "after"])
        assert "MiniLM" in rendered
        assert "| API calls | 0 | 0 |" in rendered

    def test_absent_field_renders_as_a_gap(self):
        assert "--" in provenance_table({"a": snapshot()}, ["a"])


class TestBuildComparison:
    def test_renders_every_shared_dataset(self):
        snapshots = {"a": snapshot(), "b": snapshot(bm25=0.70)}
        rendered = build_comparison(snapshots, ["a", "b"])
        assert "### scifact" in rendered
        assert "0.7000" in rendered

    def test_dataset_measured_in_only_one_snapshot_is_named_not_compared(self):
        one = snapshot()
        one["datasets"]["fiqa"] = one["datasets"]["scifact"]
        rendered = build_comparison({"a": snapshot(), "b": one}, ["a", "b"])
        assert "not compared here: fiqa" in rendered
        assert "### fiqa" not in rendered

    def test_no_shared_dataset_is_refused(self):
        a = snapshot(dataset="scifact")
        b = snapshot(dataset="fiqa")
        with pytest.raises(ComparisonError, match="nothing to"):
            build_comparison({"a": a, "b": b}, ["a", "b"])


class TestMain:
    def test_writes_a_comparison(self, tmp_path):
        write(tmp_path, "before", snapshot(bm25=0.4175))
        write(tmp_path, "after", snapshot(bm25=0.6870))
        out = tmp_path / "COMPARISON.md"
        assert main(["before", "after", "--reports", str(tmp_path)]) == 0
        assert "0.4175" in out.read_text(encoding="utf-8")

    def test_a_missing_label_fails_rather_than_writing_a_gap(self, tmp_path):
        write(tmp_path, "before", snapshot())
        with pytest.raises(ComparisonError):
            main(["before", "never_ran", "--reports", str(tmp_path)])
        assert not (tmp_path / "COMPARISON.md").exists()


class TestFormatting:
    def test_missing_value(self):
        assert fmt(None) == "--"

    def test_varying_value(self):
        assert fmt(["a", "b"]) == "varies"

    def test_metric_lookup_on_absent_dataset(self):
        assert metric_of(snapshot(), "nope", "bm25", "ndcg@10") is None
