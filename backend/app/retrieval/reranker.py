import heapq
import math
import os
from collections import Counter

from app.utils.cache import MISSING
from app.utils.hashing import sha1_short

# v2: document frequency is computed once per candidate set instead of
# once per (document, term), and the cache key now includes the
# candidate set -- a TF-IDF score is only meaningful relative to the
# set it was computed over, so keying on (query, chunk) alone could
# serve a score derived from a different candidate set.
_CACHE_VERSION = "tfidf-v2"


def _candidate_set_key(docs: list) -> str:
    """Identify the candidate set a score was computed against."""
    ids = sorted(
        str(doc.metadata.get("chunk_id") or doc.page_content[:50]) for doc in docs
    )
    return sha1_short("|".join(ids))


def rerank_documents(query: str, docs: list, limit: int, cache=None) -> list:
    """Rerank docs by TF-IDF score against ``query``.

    Document frequency is a property of the candidate set, so it is
    computed once up front rather than rescanned for every (document,
    term) pair. The previous implementation re-split every candidate
    document inside the inner loop, which made reranking cost
    O(candidates^2 * terms) -- measured at ~3.7s per query over just 50
    candidates.

    ``cache`` keys on (query, candidate set, chunk id) to skip
    recomputation when the identical query hits the identical candidate
    set, which is the repeat-query case the cache exists for.
    """
    if not docs:
        return docs

    query_terms = query.lower().split()
    tf_maps = [Counter(doc.page_content.lower().split()) for doc in docs]
    doc_lengths = [max(sum(tf.values()), 1) for tf in tf_maps]
    n = max(len(docs), 1)

    # One pass over the candidate set per distinct query term.
    idf = {}
    for term in set(query_terms):
        df = sum(1 for tf in tf_maps if term in tf)
        idf[term] = math.log((n + 1) / (df + 1)) + 1

    query_key = set_key = None
    if cache is not None:
        query_key = sha1_short(query)
        set_key = _candidate_set_key(docs)

    scored = []
    for doc, tf_map, doc_len in zip(docs, tf_maps, doc_lengths):
        cache_key = None
        if cache is not None:
            chunk_id = doc.metadata.get("chunk_id", doc.page_content[:50])
            cache_key = f"{query_key}::{set_key}::{chunk_id}::{_CACHE_VERSION}"
            cached_score = cache.get(cache_key)
            if cached_score is not MISSING:
                scored.append((cached_score, doc))
                continue

        # Repeated query terms contribute repeatedly, as before.
        score = sum(
            (tf_map[term] / doc_len) * idf[term]
            for term in query_terms
            if tf_map.get(term)
        )
        if cache is not None:
            cache.set(cache_key, score)
        scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:limit]]


class CrossEncoderReranker:
    """Re-score (query, document) pairs with a cross-encoder.

    A cross-encoder reads the query and the document together, so it can
    judge relevance that no bag-of-words score can see. That is exactly
    the gap the evaluation exposed: on SciFact the RRF hybrid surfaced
    more relevant documents than BM25 (Recall@10 0.5194 vs 0.4911) but
    ordered them worse (nDCG@10 0.3312 vs 0.4175). TF-IDF reranking
    could not convert that extra recall into ranking; this is what is
    supposed to.

    Loaded lazily, for the same reason as the embedding model: importing
    must not require torch or network, so the test suite keeps running
    offline against the TF-IDF path.
    """

    # Kept small for the same reason as the embedding batch: transient
    # activation memory is what fails first on a loaded machine.
    DEFAULT_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "16"))

    def __init__(
        self, model_name: str, cache=None, batch_size: int | None = None
    ) -> None:
        self.model_name = model_name
        self._cache = cache
        self.batch_size = batch_size or self.DEFAULT_BATCH_SIZE
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, docs: list, limit: int) -> list:
        if not docs:
            return docs
        pairs = [(query, doc.page_content) for doc in docs]
        scores = self._load().predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False
        )
        ranked = heapq.nlargest(
            limit, zip((float(s) for s in scores), range(len(docs))), key=lambda p: p[0]
        )
        return [docs[index] for _, index in ranked]


def build_reranker(model_name: str | None = None, cache=None):
    """Return a callable (query, docs, limit) -> docs.

    ``model_name`` of None keeps the TF-IDF reranker. That default is
    for offline-safety, not quality: measured on BEIR FiQA, TF-IDF
    reranking cut nDCG@10 from 0.1016 to 0.0551, so it makes the
    pipeline worse than not reranking at all.
    """
    if model_name:
        encoder = CrossEncoderReranker(model_name, cache=cache)
        return encoder.rerank
    return lambda query, docs, limit: rerank_documents(query, docs, limit, cache=cache)
