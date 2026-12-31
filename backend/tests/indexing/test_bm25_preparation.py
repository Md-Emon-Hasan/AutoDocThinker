"""Regression tests for BM25 model preparation in HybridIndex.

Before this was fixed, HybridIndex.search() tokenized the whole corpus
and constructed a fresh BM25Okapi on *every query*, making each query
cost O(corpus) -- measured at ~2.0s per query over 8k chunks. Every
test in TestBm25BuiltOncePerVersion fails against that implementation.

The rest of the file pins the correctness properties the cache must not
break: a write invalidates the model, each metadata filter keeps its own
model (so IDF stays scoped), and the tokenized corpus stays parallel to
the chunk list across every removal path.
"""

import app.indexing.hybrid_index as hybrid_index_module
from app.indexing.hybrid_index import MAX_PREPARED_FILTERS, HybridIndex
from app.ingestion.document import Document


class CountingBM25:
    """Stands in for BM25Okapi and counts how often it is constructed."""

    constructions = 0

    def __init__(self, tokenized_docs):
        type(self).constructions += 1
        self._docs = tokenized_docs

    def get_scores(self, query_tokens):
        wanted = set(query_tokens)
        return [float(len(wanted & set(doc))) for doc in self._docs]


def _patch_bm25(monkeypatch):
    CountingBM25.constructions = 0
    monkeypatch.setattr(hybrid_index_module, "BM25Okapi", CountingBM25)
    return CountingBM25


def _docs(n, start=0):
    return [
        Document(
            f"alpha beta gamma doc{i}",
            {"source_id": f"s{i}", "chunk_id": f"c{i}", "kind": "a" if i % 2 else "b"},
        )
        for i in range(start, start + n)
    ]


class TestBm25BuiltOncePerVersion:
    """These fail on the pre-fix implementation (one build per query)."""

    def test_repeated_queries_build_model_once(self, monkeypatch):
        counter = _patch_bm25(monkeypatch)
        index = HybridIndex()
        index.add(_docs(5))

        for _ in range(5):
            index.search("alpha")

        assert counter.constructions == 1

    def test_distinct_queries_build_model_once(self, monkeypatch):
        counter = _patch_bm25(monkeypatch)
        index = HybridIndex()
        index.add(_docs(5))

        for query in ("alpha", "beta", "gamma", "doc1", "doc2"):
            index.search(query)

        assert counter.constructions == 1

    def test_search_does_not_tokenize_the_corpus(self, monkeypatch):
        """Document tokenization belongs to the write path, not the read path."""
        _patch_bm25(monkeypatch)
        index = HybridIndex()
        index.add(_docs(5))

        calls = []
        real_tokenize = hybrid_index_module.search_tokenize
        monkeypatch.setattr(
            hybrid_index_module,
            "search_tokenize",
            lambda text: calls.append(text) or real_tokenize(text),
        )

        index.search("alpha")

        # Only the query itself may be tokenized during a search.
        assert calls == ["alpha"]


class TestWritesInvalidateTheModel:
    def test_add_rebuilds_model(self, monkeypatch):
        counter = _patch_bm25(monkeypatch)
        index = HybridIndex()
        index.add(_docs(3))
        index.search("alpha")

        index.add(_docs(1, start=99))
        index.search("alpha")

        assert counter.constructions == 2

    def test_added_document_is_searchable_immediately(self):
        index = HybridIndex()
        index.add(_docs(3))
        index.search("alpha")

        index.add([Document("zebra unique", {"source_id": "z", "chunk_id": "z1"})])
        found = index.search("zebra")

        assert [doc.metadata["chunk_id"] for doc in found] == ["z1"]

    def test_remove_source_rebuilds_model(self, monkeypatch):
        counter = _patch_bm25(monkeypatch)
        index = HybridIndex()
        index.add(_docs(3))
        index.search("alpha")

        index.remove_source("s1")
        index.search("alpha")

        assert counter.constructions == 2

    def test_failed_remove_does_not_invalidate(self, monkeypatch):
        counter = _patch_bm25(monkeypatch)
        index = HybridIndex()
        index.add(_docs(3))
        index.search("alpha")

        assert index.remove_source("not-a-source") is False
        index.search("alpha")

        assert counter.constructions == 1

    def test_clear_rebuilds_model(self):
        index = HybridIndex()
        index.add(_docs(3))
        assert index.search("alpha")

        index.clear()

        assert index.search("alpha") == []


class TestTokenizedCorpusStaysParallel:
    """A desynced tokenized list would score documents against the wrong text."""

    def test_remove_source_keeps_alignment(self):
        index = HybridIndex()
        index.add(
            [
                Document("alpha only", {"source_id": "a", "chunk_id": "a1"}),
                Document("beta only", {"source_id": "b", "chunk_id": "b1"}),
                Document("gamma only", {"source_id": "g", "chunk_id": "g1"}),
            ]
        )
        index.remove_source("a")

        assert [d.metadata["chunk_id"] for d in index.search("beta")] == ["b1"]
        assert [d.metadata["chunk_id"] for d in index.search("gamma")] == ["g1"]
        assert index.search("alpha") == []

    def test_remove_scope_keeps_alignment(self):
        index = HybridIndex()
        index.add(
            [
                Document(
                    "alpha only", {"source_id": "a", "chunk_id": "a1", "scope": "s:1"}
                ),
                Document(
                    "beta only", {"source_id": "b", "chunk_id": "b1", "scope": "s:2"}
                ),
            ]
        )
        assert index.remove_scope("s:1") == 1

        assert [d.metadata["chunk_id"] for d in index.search("beta")] == ["b1"]
        assert index.search("alpha") == []


class TestFilterScoping:
    def test_each_filter_gets_its_own_model(self, monkeypatch):
        """IDF must be computed over the scoped subset, not the whole index."""
        counter = _patch_bm25(monkeypatch)
        index = HybridIndex()
        index.add(_docs(6))

        index.search("alpha")
        index.search("alpha", metadata_filter={"kind": "a"})
        index.search("alpha", metadata_filter={"kind": "b"})

        assert counter.constructions == 3

    def test_same_filter_reuses_its_model(self, monkeypatch):
        counter = _patch_bm25(monkeypatch)
        index = HybridIndex()
        index.add(_docs(6))

        for _ in range(4):
            index.search("alpha", metadata_filter={"kind": "a"})

        assert counter.constructions == 1

    def test_filter_key_is_order_independent(self, monkeypatch):
        counter = _patch_bm25(monkeypatch)
        index = HybridIndex()
        index.add(_docs(6))

        index.search("alpha", metadata_filter={"kind": "a", "source_id": "s1"})
        index.search("alpha", metadata_filter={"source_id": "s1", "kind": "a"})

        assert counter.constructions == 1

    def test_filtered_search_still_respects_the_filter(self):
        index = HybridIndex()
        index.add(_docs(6))

        results = index.search("alpha", metadata_filter={"kind": "a"})

        assert results
        assert all(doc.metadata["kind"] == "a" for doc in results)

    def test_prepared_cache_is_bounded(self):
        index = HybridIndex()
        index.add(_docs(4))

        for i in range(MAX_PREPARED_FILTERS + 10):
            index.search("alpha", metadata_filter={"kind": f"k{i}"})

        assert len(index._prepared) <= MAX_PREPARED_FILTERS

    def test_empty_filtered_subset_returns_no_results(self):
        index = HybridIndex()
        index.add(_docs(4))

        assert index.search("alpha", metadata_filter={"kind": "nope"}) == []


class TestTopKSelection:
    """Taking the top k must not change which documents come back, only
    how long it takes to find them."""

    def test_ranking_matches_a_full_sort(self):
        index = HybridIndex()
        index.add(
            [
                Document(f"alpha {'beta ' * i} doc{i}", {"source_id": f"s{i}"})
                for i in range(40)
            ]
        )
        top5 = [d.metadata["source_id"] for d in index.search("alpha beta", k=5)]
        top40 = [d.metadata["source_id"] for d in index.search("alpha beta", k=40)]
        assert top5 == top40[:5]

    def test_ties_keep_insertion_order(self):
        """Identical scores must resolve deterministically, or two runs
        over the same index could disagree."""
        index = HybridIndex()
        index.add([Document("alpha beta", {"source_id": f"s{i}"}) for i in range(10)])
        first = [d.metadata["source_id"] for d in index.search("alpha", k=4)]
        second = [d.metadata["source_id"] for d in index.search("alpha", k=4)]
        assert first == second == ["s0", "s1", "s2", "s3"]

    def test_documents_without_a_query_term_are_filtered_out(self):
        index = HybridIndex()
        index.add(
            [
                Document("alpha present", {"source_id": "hit"}),
                Document("nothing at all", {"source_id": "miss"}),
            ]
        )
        assert [d.metadata["source_id"] for d in index.search("alpha", k=10)] == ["hit"]

    def test_k_larger_than_the_corpus(self):
        index = HybridIndex()
        index.add([Document("alpha", {"source_id": "s1"})])
        assert len(index.search("alpha", k=100)) == 1
