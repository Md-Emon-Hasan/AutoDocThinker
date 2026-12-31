"""Unit tests for evals.retrieval_eval.

The harness drives the project's own retrieval components, so these
tests check the glue: that chunk-level results are folded back to
document level correctly, that the signal attributed to CRAG really is
CRAG's formula, that deterministic configurations are deterministic,
and that scoring from stored runs reproduces scoring from a live run.
"""

import pytest

from app.indexing.hybrid_index import HybridIndex
from app.ingestion.document import Document
from app.retrieval.confidence import confidence_of
from app.workflows.crag.nodes import evaluate_node
from evals.datasets import BeirDataset
from evals.retrieval_eval import (
    ConfigRun,
    _persist_run,
    build_chunks,
    build_sparse_index,
    crag_confidence,
    legacy_crag_confidence,
    run_config,
    score_config,
    score_persisted_runs,
    to_document_ranking,
)


def toy_dataset(n_docs=12):
    corpus = {
        f"d{i}": f"alpha beta gamma document number {i} " * 3 for i in range(n_docs)
    }
    corpus["d0"] = "unique sentinel phrase about photosynthesis in plants"
    return BeirDataset(
        name="toy",
        split="test",
        corpus=corpus,
        queries={"q1": "unique sentinel photosynthesis", "q2": "alpha beta gamma"},
        qrels={"q1": {"d0": 1}, "q2": {"d1": 1}},
    )


def chunk(doc_id, text, position=0):
    return Document(
        text,
        {
            "doc_id": doc_id,
            "source_id": doc_id,
            "chunk_id": f"{doc_id}::{position}",
            "scope": "shared",
        },
    )


class TestBuildChunks:
    def test_every_chunk_carries_its_document_id(self):
        chunks = build_chunks(toy_dataset(5))
        assert all(c.metadata["doc_id"] in {f"d{i}" for i in range(5)} for c in chunks)

    def test_chunk_ids_are_unique(self):
        chunks = build_chunks(toy_dataset(8))
        ids = [c.metadata["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids))

    def test_no_document_is_lost(self):
        dataset = toy_dataset(8)
        chunks = build_chunks(dataset)
        assert {c.metadata["doc_id"] for c in chunks} == set(dataset.corpus)

    def test_long_documents_produce_several_chunks(self):
        dataset = BeirDataset("toy", "test", {"d0": "word " * 2000}, {}, {})
        assert len(build_chunks(dataset)) > 1


class TestToDocumentRanking:
    def test_several_chunks_of_one_document_collapse_to_one_entry(self):
        ranked = to_document_ranking(
            [chunk("d1", "x", 0), chunk("d1", "y", 1), chunk("d2", "z", 0)]
        )
        assert ranked == ["d1", "d2"]

    def test_the_best_rank_wins(self):
        """MaxP: a document is placed at the best rank any chunk reached."""
        ranked = to_document_ranking(
            [chunk("d2", "x", 0), chunk("d1", "y", 0), chunk("d2", "z", 1)]
        )
        assert ranked == ["d2", "d1"]

    def test_limit_is_respected(self):
        chunks = [chunk(f"d{i}", "x") for i in range(20)]
        assert len(to_document_ranking(chunks, limit=5)) == 5

    def test_chunks_without_a_document_id_are_skipped(self):
        assert to_document_ranking([Document("x", {})]) == []

    def test_empty_input(self):
        assert to_document_ranking([]) == []


class TestCragConfidenceMatchesProduction:
    """The eval must measure the signal production actually routes on,
    not a lookalike written in the eval folder."""

    @pytest.mark.parametrize(
        "scores", [[], [5.0], [9.0, 1.0, 1.0], [2.0, 2.0, 2.0], [100.0, 1.0]]
    )
    def test_matches_evaluate_node(self, scores):
        docs = [(Document("word " * 100, {}), s) for s in scores]
        produced = evaluate_node(
            {
                "context_docs": [doc for doc, _ in docs],
                "retrieval_confidence": confidence_of(docs),
            }
        )["confidence"]
        assert crag_confidence(docs) == pytest.approx(produced)

    def test_no_documents_scores_zero(self):
        assert crag_confidence([]) == 0.0


class TestLegacyConfidenceIsStillMeasured:
    """The replaced heuristic is scored on the same queries, so the
    improvement is a measurement rather than a recollection."""

    @pytest.mark.parametrize("n_docs", [0, 1, 3, 6, 10])
    def test_reproduces_the_old_formula(self, n_docs):
        docs = [Document("word " * 100, {}) for _ in range(n_docs)]
        if not docs:
            assert legacy_crag_confidence(docs) == 0.0
            return
        avg_len = sum(len(d.page_content) for d in docs) / len(docs)
        expected = 0.5 * min(len(docs) / 6, 1.0) + 0.5 * min(avg_len / 1500, 1.0)
        assert legacy_crag_confidence(docs) == pytest.approx(round(expected, 3))

    def test_the_old_signal_could_not_see_relevance(self):
        """Same document count, same character count, opposite content
        -- and an identical score. This is the defect that measured as
        AUROC 0.4948 and justified replacing it."""
        answer = "the answer is photosynthesis "
        noise = "zzz qqq www eee rrr ttt yyyy "
        assert len(answer) == len(noise)

        relevant = [Document(answer * 10, {}) for _ in range(6)]
        garbage = [Document(noise * 10, {}) for _ in range(6)]

        assert legacy_crag_confidence(relevant) == legacy_crag_confidence(garbage)

    def test_the_new_signal_can_see_the_difference(self):
        """The replacement reads the score distribution, so the same two
        pools are no longer indistinguishable."""
        peaked = [(Document("x", {}), s) for s in (9.0, 1.0, 1.0, 1.0)]
        flat = [(Document("x", {}), 3.0) for _ in range(4)]
        assert crag_confidence(peaked) > crag_confidence(flat)


class TestRunConfig:
    def test_bm25_is_deterministic(self):
        dataset = toy_dataset()
        sparse, _ = build_sparse_index(build_chunks(dataset))
        ids = sorted(dataset.corpus)
        first = run_config("bm25", dataset, sparse, None, ids)
        second = run_config("bm25", dataset, sparse, None, ids)
        assert first.run == second.run

    def test_random_is_deterministic_for_a_fixed_seed(self):
        dataset = toy_dataset()
        sparse, _ = build_sparse_index(build_chunks(dataset))
        ids = sorted(dataset.corpus)
        assert (
            run_config("random", dataset, sparse, None, ids, seed=7).run
            == run_config("random", dataset, sparse, None, ids, seed=7).run
        )

    def test_random_differs_between_seeds(self):
        dataset = toy_dataset(40)
        sparse, _ = build_sparse_index(build_chunks(dataset))
        ids = sorted(dataset.corpus)
        assert (
            run_config("random", dataset, sparse, None, ids, seed=1).run
            != run_config("random", dataset, sparse, None, ids, seed=2).run
        )

    def test_bm25_finds_the_obvious_answer(self):
        dataset = toy_dataset()
        sparse, _ = build_sparse_index(build_chunks(dataset))
        result = run_config("bm25", dataset, sparse, None, sorted(dataset.corpus))
        assert result.run["q1"][0] == "d0"

    def test_dense_config_without_a_dense_index_is_refused(self):
        dataset = toy_dataset()
        sparse, _ = build_sparse_index(build_chunks(dataset))
        with pytest.raises(ValueError, match="needs a dense index"):
            run_config("rrf", dataset, sparse, None, sorted(dataset.corpus))

    def test_unknown_config_is_refused(self):
        dataset = toy_dataset()
        sparse, _ = build_sparse_index(build_chunks(dataset))
        with pytest.raises(ValueError, match="unknown config"):
            run_config("nope", dataset, sparse, None, sorted(dataset.corpus))

    def test_a_latency_is_recorded_per_query(self):
        dataset = toy_dataset()
        sparse, _ = build_sparse_index(build_chunks(dataset))
        result = run_config("bm25", dataset, sparse, None, sorted(dataset.corpus))
        assert len(result.query_latencies_ms) == len(dataset.qrels)


class TestScoreConfig:
    def _run(self):
        return ConfigRun(
            config="bm25",
            run={"q1": ["d0", "dx"], "q2": ["dy", "d1"]},
            confidence={"q1": 0.9, "q2": 0.2},
            index_build_seconds=1.5,
            query_latencies_ms=[10.0, 20.0, 30.0, 40.0],
        )

    def test_reports_the_crag_calibration_not_the_generic_one(self):
        metrics = score_config(self._run(), toy_dataset(), corpus_size=12)
        assert "crag_confidence_auc" in metrics
        assert "top1_score_auc" not in metrics

    def test_latency_percentiles_are_reported(self):
        metrics = score_config(self._run(), toy_dataset(), corpus_size=12)
        assert metrics["latency_p50_ms"] == 20.0
        assert metrics["latency_p95_ms"] == 40.0

    def test_index_build_time_is_carried_through(self):
        metrics = score_config(self._run(), toy_dataset(), corpus_size=12)
        assert metrics["index_build_seconds"] == 1.5

    def test_retrieval_quality_is_scored_against_qrels(self):
        metrics = score_config(self._run(), toy_dataset(), corpus_size=12)
        assert metrics["hit_rate@10"] == pytest.approx(1.0)
        assert metrics["precision@1"] == pytest.approx(0.5)


class TestScorePersistedRuns:
    def test_rescoring_from_disk_reproduces_the_live_score(self, tmp_path):
        """The property that makes a scoring fix free: no retrieval needed."""
        dataset = toy_dataset()
        sparse, _ = build_sparse_index(build_chunks(dataset))
        live = run_config("bm25", dataset, sparse, None, sorted(dataset.corpus))
        live_metrics = score_config(live, dataset, len(dataset.corpus))

        _persist_run(tmp_path, dataset, "bm25", 0, live)
        rescored = score_persisted_runs(tmp_path, dataset, len(dataset.corpus))

        assert rescored["bm25"]["ndcg@10"] == pytest.approx(live_metrics["ndcg@10"])
        assert rescored["bm25"]["recall@10"] == pytest.approx(live_metrics["recall@10"])

    def test_several_builds_are_averaged(self, tmp_path):
        dataset = toy_dataset()
        for build, ranking in enumerate([["d0"], ["dx"]]):
            _persist_run(
                tmp_path,
                dataset,
                "dense",
                build,
                ConfigRun("dense", {"q1": ranking}, {"q1": 0.5}, 0.0, [1.0]),
            )
        rescored = score_persisted_runs(tmp_path, dataset, len(dataset.corpus))
        assert rescored["dense"]["n_repeats"] == 2
        # One build found d0, the other did not: mean hit rate is 0.5 of
        # the queries that have judgements.
        assert rescored["dense"]["hit_rate@1__std"] > 0

    def test_missing_directory_yields_nothing(self, tmp_path):
        assert score_persisted_runs(tmp_path / "absent", toy_dataset(), 10) == {}


class TestSparseIndexBuild:
    def test_all_chunks_are_indexed(self):
        chunks = build_chunks(toy_dataset(10))
        index, seconds = build_sparse_index(chunks)
        assert index.size == len(chunks)
        assert seconds >= 0.0

    def test_empty_corpus(self):
        index, _ = build_sparse_index([])
        assert isinstance(index, HybridIndex)
        assert index.size == 0
