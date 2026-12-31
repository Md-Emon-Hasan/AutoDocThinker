from app.core.config import get_config
from app.retrieval.bm25_search import bm25_search
from app.retrieval.compressor import compress_documents
from app.retrieval.confidence import DEFAULT_CONFIDENCE, confidence_of
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import build_reranker
from app.retrieval.vector_search import vector_search

_UNSET = "__unset__"


class RetrievalService:
    def __init__(
        self,
        index,
        dense_index=None,
        cache_manager=None,
        reranker_model: str | None = _UNSET,
    ) -> None:
        self.index = index
        self.dense_index = dense_index
        self.cache_manager = cache_manager
        config = get_config()
        if reranker_model is _UNSET:
            reranker_model = config.reranker_model
        self.reranker_model = reranker_model
        self.rerank_candidates = config.rerank_candidates
        self._reranker = None

    @property
    def reranker_name(self) -> str:
        return self.reranker_model or "tfidf"

    def confidence(self, query: str, metadata_filter: dict | None = None) -> float:
        """How peaked the lexical retrieval is for this query, in [0, 1).

        Read from the BM25 leg rather than from the fused ranking
        because RRF replaces scores with reciprocal ranks, which are a
        property of position, not of match quality -- their top/mean
        ratio is nearly constant and carries no signal. The BM25 score
        shape still predicts success of the *fused* result (AUROC 0.76
        on held-out SciFact test queries); see app/retrieval/confidence.
        """
        if not hasattr(self.index, "search_with_scores"):
            return DEFAULT_CONFIDENCE
        scored = self.index.search_with_scores(
            query, k=self.rerank_candidates, metadata_filter=metadata_filter
        )
        return confidence_of(scored)

    def retrieve(self, query: str, k: int, metadata_filter: dict | None = None) -> list:
        # Over-fetch so the reranker has something to reorder, but cap
        # the pool: a cross-encoder scores every candidate against the
        # query, so depth is paid for linearly in inference. The cap
        # never goes below k -- a caller asking for k results must still
        # be able to get k.
        candidates = max(k, min(k * 3, self.rerank_candidates))
        if self.dense_index is not None:
            # Genuine dense+sparse fusion: two independent result sets,
            # combined via reciprocal rank fusion.
            groups = [
                vector_search(self.dense_index, query, candidates, metadata_filter),
                bm25_search(self.index, query, candidates, metadata_filter),
            ]
        else:
            groups = [
                self.index.search(query, k=candidates, metadata_filter=metadata_filter)
            ]
        fused = reciprocal_rank_fusion(groups, candidates)
        reranked = self._rerank(query, fused, k)
        return compress_documents(reranked)

    def _rerank(self, query: str, docs: list, k: int) -> list:
        """Build the reranker once, on first use.

        Deferred rather than built in __init__ because a cross-encoder
        loads model weights, and plenty of callers construct a
        RetrievalService without ever retrieving.
        """
        if self._reranker is None:
            rerank_cache = (
                self.cache_manager.rerank
                if self.cache_manager is not None and self.cache_manager.enabled
                else None
            )
            self._reranker = build_reranker(self.reranker_model, cache=rerank_cache)
        return self._reranker(query, docs, k)


def hybrid_retrieve(
    index, query: str, k: int, metadata_filter: dict | None = None
) -> list:
    return RetrievalService(index).retrieve(query, k, metadata_filter)
