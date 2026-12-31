import heapq
import json
from typing import Any
from uuid import uuid4

from rank_bm25 import BM25Okapi

from app.indexing.deduplication import already_ingested
from app.indexing.locking import new_lock
from app.indexing.tokenizer import search_tokenize
from app.retrieval.filters import matches_filter

DEFAULT_SCOPE = "shared"

# How many distinct metadata filters keep a prepared BM25 model alive.
# Unfiltered search (the common path) uses the "*" key and is never
# evicted by filtered traffic alone.
MAX_PREPARED_FILTERS = 32


class HybridIndex:
    def __init__(self) -> None:
        self._lock = new_lock()
        self._chunks: list[Any] = []
        # Tokenized form of self._chunks, kept strictly parallel to it.
        # Maintained on write so that read (search) never tokenizes.
        self._tokenized: list[list[str]] = []
        self._source_ids: set[str] = set()
        self._source_map: dict[str, str] = {}  # source_id → display name
        self._version = 0
        # filter key → (version, chunks, tokenized, BM25Okapi | None)
        self._prepared: dict[str, tuple[int, list, list, Any]] = {}

    def _bump_version(self) -> None:
        """Invalidate every prepared BM25 model. Any write must call this.

        Serving a BM25 model built before a write would silently answer
        from a stale corpus, so the cache is dropped wholesale rather
        than patched.
        """
        self._version += 1
        self._prepared.clear()

    @staticmethod
    def _filter_key(metadata_filter: dict | None) -> str:
        if not metadata_filter:
            return "*"
        return json.dumps(metadata_filter, sort_keys=True, default=str)

    def _prepare(self, metadata_filter: dict | None) -> tuple[list, list, Any]:
        """Return (chunks, tokenized, bm25) for the filtered corpus.

        Restricts the corpus to matching documents BEFORE BM25 scoring:
        filtering after scoring would compute IDF/avg-doc-len over the
        wrong corpus (the whole index instead of the scoped subset),
        silently skewing relevance for any caller that passes a filter.
        That is why each distinct filter gets its own BM25 model.

        The model and the tokenized corpus are built once per (version,
        filter), not once per query. Building them inside search() made
        every query cost O(corpus): ~2.0s per query at 8k chunks.
        """
        key = self._filter_key(metadata_filter)
        cached = self._prepared.get(key)
        if cached is not None and cached[0] == self._version:
            return cached[1], cached[2], cached[3]

        if not metadata_filter:
            chunks, tokenized = list(self._chunks), list(self._tokenized)
        else:
            chunks, tokenized = [], []
            for doc, doc_tokens in zip(self._chunks, self._tokenized):
                if matches_filter(doc.metadata, metadata_filter):
                    chunks.append(doc)
                    tokenized.append(doc_tokens)

        bm25 = BM25Okapi(tokenized) if tokenized else None
        if key not in self._prepared and len(self._prepared) >= MAX_PREPARED_FILTERS:
            self._prepared.pop(next(iter(self._prepared)))
        self._prepared[key] = (self._version, chunks, tokenized, bm25)
        return chunks, tokenized, bm25

    def clear(self) -> None:
        with self._lock:
            self._chunks = []
            self._tokenized = []
            self._source_ids = set()
            self._source_map = {}
            self._bump_version()

    def add(self, chunks: list) -> int:
        if not chunks:
            return 0
        incoming = {chunk.metadata.get("source_id", "") for chunk in chunks}
        with self._lock:
            if already_ingested(self._source_ids, incoming):
                return 0
            for chunk in chunks:
                chunk.metadata["chunk_id"] = chunk.metadata.get("chunk_id") or str(
                    uuid4()
                )
                chunk.metadata.setdefault("scope", DEFAULT_SCOPE)
                sid = chunk.metadata["source_id"]
                self._chunks.append(chunk)
                self._tokenized.append(search_tokenize(chunk.page_content))
                self._source_ids.add(sid)
                self._source_map[sid] = chunk.metadata.get("source", sid)
            self._bump_version()
            return len(chunks)

    def remove_source(self, source_id: str) -> bool:
        with self._lock:
            if source_id not in self._source_ids:
                return False
            kept = [
                (c, t)
                for c, t in zip(self._chunks, self._tokenized)
                if c.metadata.get("source_id") != source_id
            ]
            self._chunks = [c for c, _ in kept]
            self._tokenized = [t for _, t in kept]
            self._source_ids.discard(source_id)
            self._source_map.pop(source_id, None)
            self._bump_version()
            return True

    def remove_scope(self, scope: str) -> int:
        """Remove every chunk belonging to ``scope``. Returns count removed.

        Used for session lifecycle: deleting a session removes its chunks
        from the index without needing to know its individual source ids.
        """
        with self._lock:
            keep: list[Any] = []
            keep_tokens: list[list[str]] = []
            removed = 0
            surviving_sources: set[str] = set()
            for chunk, chunk_tokens in zip(self._chunks, self._tokenized):
                if chunk.metadata.get("scope") == scope:
                    removed += 1
                else:
                    keep.append(chunk)
                    keep_tokens.append(chunk_tokens)
                    sid = chunk.metadata.get("source_id")
                    if sid:
                        surviving_sources.add(sid)
            if removed:
                self._chunks = keep
                self._tokenized = keep_tokens
                self._source_ids &= surviving_sources
                self._source_map = {
                    sid: name
                    for sid, name in self._source_map.items()
                    if sid in surviving_sources
                }
                self._bump_version()
            return removed

    @property
    def version(self) -> int:
        return self._version

    @property
    def scope_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for chunk in self._chunks:
            scope = chunk.metadata.get("scope", DEFAULT_SCOPE)
            counts[scope] = counts.get(scope, 0) + 1
        return counts

    def search_with_scores(
        self, query: str, k: int = 8, metadata_filter: dict | None = None
    ) -> list[tuple]:
        """Top-k as ``(document, bm25_score)``, best first.

        The scores are exposed because the *shape* of the score
        distribution is the one retrieval-quality signal available
        without a second model: the ratio of the top score to the mean
        of the pool predicts whether retrieval succeeded with AUROC
        0.76-0.82, where the heuristic it replaces measured 0.49 (see
        app/retrieval/confidence.py). Returning only the documents
        throws that away.
        """
        q_tokens = search_tokenize(query)
        if not q_tokens:
            return []
        with self._lock:
            candidates, tokenized_docs, bm25 = self._prepare(metadata_filter)
            if not candidates or bm25 is None:
                return []
            scores = bm25.get_scores(q_tokens)
        query_terms = set(q_tokens)
        # BM25 scores can legitimately go negative on tiny corpora (a term
        # appearing in most/all documents gets a negative idf) — that's not
        # a signal of "no match", so rank by score but only keep documents
        # that actually contain at least one query term.
        # Only the top k matter, so take them in O(n log k) instead of
        # fully ordering the corpus at O(n log n). At 60k chunks a full
        # sort was the dominant per-query cost. heapq.nlargest is
        # documented as equivalent to sorted(..., reverse=True)[:k], and
        # its key-decoration breaks ties on insertion order without ever
        # comparing the documents themselves.
        ranked = heapq.nlargest(
            k, zip(scores, candidates, tokenized_docs), key=lambda item: item[0]
        )
        return [
            (doc, float(score))
            for score, doc, doc_tokens in ranked
            if query_terms & set(doc_tokens)
        ]

    def search(
        self, query: str, k: int = 8, metadata_filter: dict | None = None
    ) -> list:
        return [doc for doc, _ in self.search_with_scores(query, k, metadata_filter)]

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def sources(self) -> list[str]:
        return sorted(self._source_map.values())

    @property
    def source_details(self) -> list[dict]:
        return sorted(
            [
                {"source_id": sid, "name": name}
                for sid, name in self._source_map.items()
            ],
            key=lambda x: x["name"],
        )
