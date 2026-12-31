"""Unit tests for the retrieval confidence signal.

CRAG spends an API call whenever this number falls below a threshold,
so the properties worth pinning are the ones that decide that: it must
rise with how peaked the retrieval was, it must refuse to claim
confidence it cannot justify, and it must stay monotone in the raw
ratio -- a non-monotone transform would silently change the AUROC the
signal was chosen for.
"""

import pytest

from app.indexing.hybrid_index import HybridIndex
from app.ingestion.document import Document
from app.retrieval.confidence import (
    confidence_of,
    peakedness,
    retrieval_confidence,
)
from app.workflows.crag.edges import needs_web_search
from app.workflows.crag.nodes import evaluate_node, retrieve_node


class TestPeakedness:
    def test_flat_pool_is_one(self):
        assert peakedness([2.0, 2.0, 2.0]) == 1.0

    def test_a_dominant_top_result_scores_higher(self):
        assert peakedness([10.0, 1.0, 1.0]) > peakedness([3.0, 2.0, 1.0])

    def test_no_documents_claims_nothing(self):
        assert peakedness([]) == 0.0

    def test_single_document_is_flat_not_perfect(self):
        """One result is not evidence of a peak; it is one data point."""
        assert peakedness([7.5]) == 1.0

    def test_non_positive_mean_claims_nothing(self):
        """BM25 goes negative when a term appears in most documents.
        A ratio across a sign change is arithmetic, not a measurement."""
        assert peakedness([-1.0, -2.0, -3.0]) == 0.0

    def test_zero_scores_claim_nothing(self):
        assert peakedness([0.0, 0.0]) == 0.0


class TestRetrievalConfidence:
    def test_bounded_below_by_zero(self):
        assert retrieval_confidence([1.0, 1.0, 1.0]) == 0.0

    def test_bounded_above_by_one(self):
        assert retrieval_confidence([1e9, 0.001]) < 1.0

    def test_known_points(self):
        assert retrieval_confidence([2.0, 0.0]) == 0.5  # mean 1.0, ratio 2.0
        assert retrieval_confidence([3.0, 1.0]) == 0.333  # mean 2.0, ratio 1.5
        assert retrieval_confidence([4.0, 0.0, 0.0, 0.0]) == 0.75  # ratio 4.0

    def test_is_monotone_in_the_ratio(self):
        """The AUROC this signal was selected on is a property of the
        ranking, so any transform applied to it has to preserve order."""
        pools = [
            [1.0, 1.0, 1.0],
            [2.0, 1.0, 1.0],
            [5.0, 1.0, 1.0],
            [50.0, 1.0, 1.0],
        ]
        values = [retrieval_confidence(p) for p in pools]
        assert values == sorted(values)

    def test_empty_retrieval_is_not_confident(self):
        assert retrieval_confidence([]) == 0.0

    def test_accepts_document_score_pairs(self):
        docs = [(Document("a", {}), 9.0), (Document("b", {}), 1.0)]
        assert confidence_of(docs) == retrieval_confidence([9.0, 1.0])


class TestHybridIndexScores:
    def _index(self):
        index = HybridIndex()
        index.add(
            [
                Document(
                    "quantum entanglement in photons",
                    {"chunk_id": "a", "source_id": "s1", "source": "s1"},
                ),
                Document(
                    "entanglement experiments",
                    {"chunk_id": "b", "source_id": "s2", "source": "s2"},
                ),
                Document(
                    "a recipe for bread",
                    {"chunk_id": "c", "source_id": "s3", "source": "s3"},
                ),
            ]
        )
        return index

    def test_scores_accompany_the_documents(self):
        scored = self._index().search_with_scores("quantum entanglement", k=5)
        assert scored
        assert all(isinstance(score, float) for _, score in scored)

    def test_scores_are_in_descending_order(self):
        scored = self._index().search_with_scores("quantum entanglement", k=5)
        values = [score for _, score in scored]
        assert values == sorted(values, reverse=True)

    def test_search_returns_exactly_the_same_documents(self):
        """search() is now a projection of search_with_scores(); if the
        two could disagree, every existing caller would be at risk."""
        index = self._index()
        plain = index.search("quantum entanglement", k=5)
        scored = index.search_with_scores("quantum entanglement", k=5)
        assert [d.page_content for d in plain] == [d.page_content for d, _ in scored]

    def test_a_query_with_no_usable_tokens_scores_nothing(self):
        assert self._index().search_with_scores("!!! ???", k=5) == []


class _StubRetrieval:
    def __init__(self, confidence=0.9, docs=None):
        self._confidence = confidence
        self._docs = docs if docs is not None else [Document("x", {})]
        self.seen = []

    def retrieve(self, query, k, metadata_filter=None):
        return self._docs

    def confidence(self, query, metadata_filter=None):
        self.seen.append((query, metadata_filter))
        return self._confidence


class TestCragRouting:
    def test_confidence_is_captured_before_the_scores_are_discarded(self):
        """Fusion, reranking and compression all drop the scores, so a
        node that reads only context_docs cannot recover this."""
        retrieval = _StubRetrieval(confidence=0.82)
        state = retrieve_node(
            {"input": "q", "metadata_filter": {"scope": "s"}}, retrieval
        )
        assert state["retrieval_confidence"] == 0.82
        assert retrieval.seen == [("q", {"scope": "s"})]

    def test_evaluate_publishes_the_captured_confidence(self):
        state = evaluate_node(
            {"context_docs": [Document("x", {})], "retrieval_confidence": 0.82}
        )
        assert state["confidence"] == 0.82

    def test_empty_retrieval_is_never_confident(self):
        """A confident score over an empty result set would route an
        unanswerable query straight past the fallback."""
        state = evaluate_node({"context_docs": [], "retrieval_confidence": 0.99})
        assert state["confidence"] == 0.0

    def test_a_retrieval_without_scores_does_not_fake_a_number(self):
        class NoConfidence:
            def retrieve(self, query, k, metadata_filter=None):
                return [Document("x", {})]

        state = retrieve_node({"input": "q"}, NoConfidence())
        assert state["retrieval_confidence"] == 0.0
        assert needs_web_search(evaluate_node(state)) is True

    @pytest.mark.parametrize(
        "confidence,expected",
        [(0.0, True), (0.44, True), (0.45, False), (0.9, False)],
    )
    def test_threshold_is_the_measured_one(self, confidence, expected):
        assert needs_web_search({"confidence": confidence}) is expected

    def test_an_explicit_threshold_still_wins(self):
        assert needs_web_search({"confidence": 0.5}, threshold=0.8) is True
