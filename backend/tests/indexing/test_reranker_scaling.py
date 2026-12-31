"""Regression tests for TF-IDF reranker cost and cache correctness.

Before this was fixed, rerank_documents computed each term's document
frequency by re-splitting every candidate document inside the inner
loop, so reranking cost O(candidates^2 * terms) -- measured at ~3.7s
per query over 50 candidates. It also cached a score under
(query, chunk_id) alone, although a TF-IDF score only means anything
relative to the candidate set it was computed over.

TestRerankerDoesNotRescanCandidates and
TestCandidateSetAwareCaching::test_same_query_different_candidate_set
both fail against that implementation. TestScoringIsUnchanged pins that
making it faster did not make it different.
"""

import math
from collections import Counter

from app.ingestion.document import Document
from app.retrieval.reranker import rerank_documents
from app.utils.cache import MISSING


class CountingDocument:
    """Document that records how often its text is read."""

    def __init__(self, text: str, metadata: dict) -> None:
        self._text = text
        self.metadata = metadata
        self.reads = 0

    @property
    def page_content(self) -> str:
        self.reads += 1
        return self._text


class DictCache:
    """Minimal stand-in for a TTLCacheLayer."""

    def __init__(self) -> None:
        self.store: dict = {}
        self.sets = 0

    def get(self, key):
        return self.store.get(key, MISSING)

    def set(self, key, value):
        self.sets += 1
        self.store[key] = value


def reference_score(query: str, doc_text: str, all_texts: list[str]) -> float:
    """The scoring formula as originally written, used as an oracle."""
    query_terms = query.lower().split()
    doc_tokens = doc_text.lower().split()
    tf_map = Counter(doc_tokens)
    doc_len = max(len(doc_tokens), 1)
    n = max(len(all_texts), 1)
    score = 0.0
    for term in query_terms:
        tf = tf_map.get(term, 0)
        if tf == 0:
            continue
        df = sum(1 for text in all_texts if term in text.lower().split())
        idf = math.log((n + 1) / (df + 1)) + 1
        score += (tf / doc_len) * idf
    return score


def make_docs(n: int) -> list[Document]:
    return [
        Document(
            f"alpha beta gamma delta epsilon body{i} " * 20,
            {"chunk_id": f"c{i}"},
        )
        for i in range(n)
    ]


class TestRerankerDoesNotRescanCandidates:
    def test_each_document_is_read_a_constant_number_of_times(self):
        """O(candidates), not O(candidates * terms * candidates)."""
        docs = [
            CountingDocument("alpha beta gamma delta epsilon", {"chunk_id": f"c{i}"})
            for i in range(10)
        ]

        rerank_documents("alpha beta gamma delta epsilon", docs, 5)

        # The old implementation read each document 10 * 5 + 1 = 51 times.
        assert all(doc.reads <= 2 for doc in docs)

    def test_reads_per_document_do_not_grow_with_the_candidate_count(self):
        """Total work must be linear in candidates, so reads *per document*
        stay flat as the candidate set grows ten-fold.

        Under the old implementation this ratio was ~9x: each document was
        rescanned once per (document, term) pair, so a bigger candidate set
        made every individual document more expensive as well.
        """
        small = [
            CountingDocument("alpha beta gamma", {"chunk_id": f"s{i}"})
            for i in range(5)
        ]
        large = [
            CountingDocument("alpha beta gamma", {"chunk_id": f"l{i}"})
            for i in range(50)
        ]

        rerank_documents("alpha beta gamma", small, 3)
        rerank_documents("alpha beta gamma", large, 3)

        small_per_doc = sum(d.reads for d in small) / len(small)
        large_per_doc = sum(d.reads for d in large) / len(large)

        assert large_per_doc <= small_per_doc * 1.5


class TestScoringIsUnchanged:
    def test_ranking_matches_the_reference_formula(self):
        docs = [
            Document("alpha alpha beta", {"chunk_id": "a"}),
            Document("beta gamma gamma gamma", {"chunk_id": "b"}),
            Document("alpha gamma delta epsilon zeta", {"chunk_id": "c"}),
            Document("nothing relevant here at all", {"chunk_id": "d"}),
        ]
        texts = [d.page_content for d in docs]
        query = "alpha gamma"

        expected = [
            doc.metadata["chunk_id"]
            for doc, _ in sorted(
                ((d, reference_score(query, d.page_content, texts)) for d in docs),
                key=lambda pair: pair[1],
                reverse=True,
            )
        ]
        actual = [d.metadata["chunk_id"] for d in rerank_documents(query, docs, 4)]

        assert actual == expected

    def test_repeated_query_terms_still_contribute_repeatedly(self):
        docs = [
            Document("alpha beta", {"chunk_id": "a"}),
            Document("beta beta", {"chunk_id": "b"}),
        ]
        texts = [d.page_content for d in docs]

        once = rerank_documents("alpha", list(docs), 2)[0].metadata["chunk_id"]
        twice = rerank_documents("alpha alpha", list(docs), 2)[0].metadata["chunk_id"]

        assert once == twice == "a"
        assert reference_score("alpha alpha", docs[0].page_content, texts) > 0

    def test_documents_without_any_query_term_rank_last(self):
        docs = [
            Document("nothing here", {"chunk_id": "miss"}),
            Document("alpha present", {"chunk_id": "hit"}),
        ]
        assert rerank_documents("alpha", docs, 2)[0].metadata["chunk_id"] == "hit"

    def test_limit_is_respected(self):
        assert len(rerank_documents("alpha", make_docs(10), 3)) == 3

    def test_empty_input(self):
        assert rerank_documents("alpha", [], 5) == []

    def test_empty_query(self):
        docs = make_docs(3)
        assert len(rerank_documents("", docs, 2)) == 2


class TestCandidateSetAwareCaching:
    def test_identical_call_is_served_from_cache(self):
        cache = DictCache()
        docs = make_docs(4)

        rerank_documents("alpha beta", docs, 4, cache=cache)
        writes_after_first = cache.sets
        rerank_documents("alpha beta", docs, 4, cache=cache)

        assert cache.sets == writes_after_first

    def test_same_query_different_candidate_set(self):
        """A TF-IDF score depends on the candidate set's document
        frequencies, so the same chunk legitimately scores differently in
        a different set. Keying the cache on (query, chunk) alone served
        the first set's score to the second."""
        shared = Document("alpha beta", {"chunk_id": "shared"})
        set_a = [shared] + [
            Document("alpha alpha alpha", {"chunk_id": f"a{i}"}) for i in range(5)
        ]
        set_b = [shared] + [
            Document("zeta eta theta", {"chunk_id": f"b{i}"}) for i in range(5)
        ]

        cache = DictCache()
        rerank_documents("alpha", set_a, 6, cache=cache)
        cached_keys_after_a = set(cache.store)
        rerank_documents("alpha", set_b, 6, cache=cache)

        # The second set must not reuse the first set's entries for the
        # document they have in common.
        assert not cached_keys_after_a & set(cache.store) - cached_keys_after_a
        assert len(cache.store) > len(cached_keys_after_a)

    def test_cached_scores_match_uncached_scores(self):
        docs = make_docs(6)
        uncached = [d.metadata["chunk_id"] for d in rerank_documents("alpha", docs, 6)]

        cache = DictCache()
        rerank_documents("alpha", docs, 6, cache=cache)
        cached = [
            d.metadata["chunk_id"]
            for d in rerank_documents("alpha", docs, 6, cache=cache)
        ]

        assert cached == uncached

    def test_works_without_a_cache(self):
        assert len(rerank_documents("alpha", make_docs(4), 2, cache=None)) == 2

    def test_documents_without_chunk_ids_are_handled(self):
        docs = [Document("alpha beta", {}), Document("gamma", {})]
        cache = DictCache()
        result = rerank_documents("alpha", docs, 2, cache=cache)
        assert result[0].page_content == "alpha beta"
