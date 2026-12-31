"""Tier 0: retrieval ablation over BEIR datasets. Zero API calls.

Every configuration is driven through the project's own components --
``HybridIndex`` for BM25, ``ChromaStore`` for the dense leg,
``reciprocal_rank_fusion`` and ``RetrievalService`` for the production
path -- so the numbers describe the shipped system, not a re-implementation
of it that happens to live in the eval folder.

The six configurations answer one question each:

====================  ==========================================
``random``            the floor: what any ranking must beat
``bm25``              the simple thing the project claims to beat
``dense``             what the dense leg contributes on its own
``rrf``               whether fusing the two legs adds anything
``rrf_rerank``        today's production path, end to end
(no-retrieval LLM)    lives in Tier 1, where generation is scored
====================  ==========================================

Chunk-to-document mapping: the corpus is chunked by the production
``ChunkOptimizer``, so one judged document can produce several chunks.
Documents are ranked by the best rank any of their chunks achieved
(MaxP), de-duplicated keeping the first occurrence. qrels are at
document level, so scoring happens there too.

Determinism: the only stochastic configuration is ``random``, which is
seeded. Everything else is a pure function of the index contents.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import get_config
from app.indexing.chroma_store import ChromaStore
from app.indexing.hybrid_index import HybridIndex
from app.indexing.tokenizer import STEMMER_NAME
from app.ingestion.chunk_optimizer import SINGLE_CHUNK_RATIO, ChunkOptimizer
from app.ingestion.document import Document
from app.retrieval.confidence import confidence_of
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.service import RetrievalService
from app.utils.cache import MISSING
from evals.checkpoint import atomic_write_json, read_json
from evals.datasets import BeirDataset, evaluation_queries
from evals.ir_metrics import (
    DEFAULT_KS,
    aggregate_repeats,
    alias_report,
    evaluate_run,
    percentile,
    roc_auc,
)

CONFIGS = ("random", "bm25", "dense", "rrf", "rrf_rerank")
# Configurations whose results depend on the (non-reproducible) dense
# index, and therefore have to be repeated to get a noise floor.
DENSE_CONFIGS = ("dense", "rrf", "rrf_rerank")

# Chunks fetched per query before de-duplicating to documents. Generous
# enough that every configuration can still fill REPORT_K documents
# after several chunks collapse into one document.
FETCH_CHUNKS = 50
REPORT_K = DEFAULT_KS
MAX_DOCS_PER_QUERY = max(REPORT_K)

# Chroma rejects oversized upserts; this stays under its default cap.
# Smaller than Chroma allows on purpose: each upsert embeds its whole
# batch, and the transient tensors are what exhaust memory first on a
# loaded machine. Throughput barely changes; peak memory does.
CHROMA_BATCH = 256
INDEX_BATCH = 2000


@dataclass
class ConfigRun:
    """One configuration's ranked results plus how long it took."""

    config: str
    run: dict[str, list[str]]
    confidence: dict[str, float]
    index_build_seconds: float
    query_latencies_ms: list[float]
    # The heuristic the shipped signal replaced, recorded on the same
    # queries so the replacement is compared against a measurement
    # rather than against a remembered number.
    legacy_confidence: dict[str, float] = field(default_factory=dict)


class UnboundedEmbeddingCache:
    """A plain dict cache shared across the repeated index builds.

    Embedding a chunk is deterministic -- the same text and model always
    give the same vector -- so encoding the corpus once per build would
    repeat identical work. What the repeats exist to measure is the
    *HNSW construction*, which is not deterministic, and that is still
    performed independently for every build.

    Unbounded on purpose: a TTL cache with a maxsize would evict part of
    the corpus mid-build and quietly re-encode it, turning a measurement
    of index construction into a measurement of cache eviction.
    """

    def __init__(self) -> None:
        self._store: dict = {}
        self.hits = 0
        self.misses = 0

    def get(self, key):
        if key in self._store:
            self.hits += 1
            return self._store[key]
        self.misses += 1
        return MISSING

    def set(self, key, value) -> None:
        if value is not None:
            self._store[key] = value

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "entries": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total else 0.0,
        }


class _EmbeddingCacheManager:
    """Adapts a bare cache to the cache_manager shape ChromaStore expects."""

    def __init__(self, embeddings) -> None:
        self.embeddings = embeddings
        self.enabled = embeddings is not None


def model_tag(model_name: str | None) -> str:
    """Filesystem-safe short name for a model id, for index directories."""
    if not model_name:
        return ""
    return re.sub(r"[^A-Za-z0-9]+", "-", model_name.split("/")[-1]).strip("-").lower()


def legacy_crag_confidence(docs: list) -> float:
    """The routing signal CRAG used before it was measured.

    Kept so the replacement can be compared against it on the same
    queries rather than against a remembered number. Derived from the
    number of chunks and their average length -- never from the query
    -- which is why its AUROC against "did retrieval succeed" measured
    0.4948 on SciFact test: a coin flip.
    """
    if not docs:
        return 0.0
    avg_len = sum(len(d.page_content) for d in docs) / len(docs)
    count_score = min(len(docs) / 6, 1.0)
    len_score = min(avg_len / 1500, 1.0)
    return round(0.5 * count_score + 0.5 * len_score, 3)


def crag_confidence(scored_chunks: list) -> float:
    """The routing signal CRAG uses now, exactly as production computes it.

    See app/retrieval/confidence.py. Takes ``(document, score)`` pairs
    because the signal lives in the score distribution; a configuration
    that cannot produce scores (``random``, and the dense leg, whose
    distances are not comparable) reports 0.0 rather than a number that
    would look like a measurement.
    """
    return confidence_of(scored_chunks)


def build_chunks(dataset: BeirDataset) -> list[Document]:
    """Chunk the corpus the way ingestion would, keeping the document id."""
    optimizer = ChunkOptimizer()
    chunks: list[Document] = []
    for doc_id, text in dataset.corpus.items():
        pieces = optimizer.split([Document(text, {})], file_type="txt")
        for position, piece in enumerate(pieces):
            chunks.append(
                Document(
                    piece.page_content,
                    {
                        "source_id": doc_id,
                        "source": doc_id,
                        "doc_id": doc_id,
                        "chunk_id": f"{doc_id}::{position}",
                        "scope": "shared",
                    },
                )
            )
    return chunks


def build_sparse_index(chunks: list[Document]) -> tuple[HybridIndex, float]:
    index = HybridIndex()
    started = time.perf_counter()
    for start in range(0, len(chunks), INDEX_BATCH):
        index.add(chunks[start : start + INDEX_BATCH])
    return index, time.perf_counter() - started


def build_dense_index(
    chunks: list[Document],
    persist_directory: Path,
    embedding_model: str | None = None,
    embedding_cache=None,
) -> tuple[ChromaStore, float, bool]:
    """Build (or reuse) one persisted dense index.

    ChromaDB's HNSW construction is not reproducible: building twice
    over identical input yields indexes that agree on the head of the
    ranking but diverge in the tail (measured: 9/20 queries produced an
    identical top-50 across two builds, first divergence around rank
    22). There is no seed knob in chromadb 1.5.0, and forcing
    ``hnsw:num_threads = 1`` does not fix it.

    So the index is persisted and reused, which makes a given snapshot
    exactly reproducible, and the caller builds several indexes to
    measure how much the ranking moves between builds. That spread is
    the noise floor any claimed improvement has to clear.

    Returns (store, seconds, reused).
    """
    store = ChromaStore(
        domain="eval",
        persist_directory=persist_directory,
        embedding_model=embedding_model,
        cache_manager=_EmbeddingCacheManager(embedding_cache),
    )
    if store._collection.count() == len(chunks):
        return store, 0.0, True
    started = time.perf_counter()
    store.clear()
    for start in range(0, len(chunks), CHROMA_BATCH):
        store.add(chunks[start : start + CHROMA_BATCH])
    return store, time.perf_counter() - started, False


def to_document_ranking(chunks: list, limit: int = MAX_DOCS_PER_QUERY) -> list[str]:
    """Collapse a chunk ranking to a document ranking (MaxP, first wins)."""
    seen: list[str] = []
    for chunk in chunks:
        doc_id = chunk.metadata.get("doc_id")
        if doc_id and doc_id not in seen:
            seen.append(doc_id)
            if len(seen) >= limit:
                break
    return seen


def run_config(
    config: str,
    dataset: BeirDataset,
    sparse: HybridIndex,
    dense: ChromaStore | None,
    all_doc_ids: list[str],
    seed: int = 0,
    reranker_model: str | None = None,
) -> ConfigRun:
    """Execute one configuration over every judged query.

    ``dense`` may be None only for configurations that do not use it
    (``random``, ``bm25``); the dense-dependent ones always receive one.
    """
    if config in DENSE_CONFIGS and dense is None:
        raise ValueError(f"config '{config}' needs a dense index")
    queries = evaluation_queries(dataset)
    rng = random.Random(seed)
    service = RetrievalService(sparse, dense_index=dense, reranker_model=reranker_model)

    run: dict[str, list[str]] = {}
    confidence: dict[str, float] = {}
    legacy_confidence: dict[str, float] = {}
    latencies: list[float] = []

    for query_id, query_text in queries.items():
        started = time.perf_counter()
        scored: list[tuple] = []
        if config == "random":
            chunks = []
            ranked = rng.sample(all_doc_ids, min(MAX_DOCS_PER_QUERY, len(all_doc_ids)))
        elif config == "bm25":
            scored = sparse.search_with_scores(query_text, k=FETCH_CHUNKS)
            chunks = [doc for doc, _ in scored]
            ranked = to_document_ranking(chunks)
        elif config == "dense":
            chunks = dense.search(query_text, k=FETCH_CHUNKS)
            ranked = to_document_ranking(chunks)
        elif config == "rrf":
            scored = sparse.search_with_scores(query_text, k=FETCH_CHUNKS)
            chunks = reciprocal_rank_fusion(
                [
                    dense.search(query_text, k=FETCH_CHUNKS),
                    [doc for doc, _ in scored],
                ],
                FETCH_CHUNKS,
            )
            ranked = to_document_ranking(chunks)
        elif config == "rrf_rerank":
            scored = sparse.search_with_scores(query_text, k=FETCH_CHUNKS)
            chunks = service.retrieve(query_text, FETCH_CHUNKS)
            ranked = to_document_ranking(chunks)
        else:
            raise ValueError(f"unknown config '{config}'")

        latencies.append((time.perf_counter() - started) * 1000.0)
        run[query_id] = ranked
        confidence[query_id] = crag_confidence(scored)
        legacy_confidence[query_id] = legacy_crag_confidence(chunks)

    return ConfigRun(
        config=config,
        run=run,
        confidence=confidence,
        legacy_confidence=legacy_confidence,
        index_build_seconds=0.0,
        query_latencies_ms=latencies,
    )


def score_config(
    config_run: ConfigRun, dataset: BeirDataset, corpus_size: int
) -> dict[str, object]:
    """Pure function over a stored run -- recomputable with no retrieval."""
    results = evaluate_run(
        config_run.run,
        dataset.qrels,
        ks=REPORT_K,
        corpus_size=corpus_size,
        top_scores=config_run.confidence,
    )

    # Calibration of the signal CRAG actually routes on: does a higher
    # confidence predict that retrieval found a relevant document at all?
    # Does the routing signal predict whether retrieval actually
    # succeeded? Both the shipped signal and the heuristic it replaced
    # are scored on the identical queries and labels, so the comparison
    # is a measurement rather than a recollection.
    labels, scores, legacy = [], [], []
    for query_id, graded in dataset.qrels.items():
        relevant = {d for d, gain in graded.items() if gain > 0}
        if not relevant:
            continue
        ranked = config_run.run.get(query_id, [])
        labels.append(1 if any(d in relevant for d in ranked[: max(REPORT_K)]) else 0)
        scores.append(config_run.confidence.get(query_id, 0.0))
        legacy.append(config_run.legacy_confidence.get(query_id, 0.0))
    results["crag_confidence_auc"] = roc_auc(scores, labels)
    results["legacy_confidence_auc"] = roc_auc(legacy, labels)
    results.pop("top1_score_auc", None)

    latencies = config_run.query_latencies_ms
    results["latency_p50_ms"] = percentile(latencies, 50)
    results["latency_p95_ms"] = percentile(latencies, 95)
    results["latency_p99_ms"] = percentile(latencies, 99)
    results["index_build_seconds"] = round(config_run.index_build_seconds, 3)
    return results


def run_dataset(
    dataset: BeirDataset,
    index_root: Path,
    runs_dir: Path,
    configs: tuple[str, ...] = CONFIGS,
    seed: int = 0,
    repeats: int = 3,
    embedding_model: str | None = None,
    reranker_model: str | None = None,
    progress=None,
) -> dict[str, object]:
    """Run every configuration, repeating the dense-dependent ones.

    ``random`` and ``bm25`` touch no dense index and are deterministic
    given the seed, so repeating them would only spend time to confirm a
    zero. They run once and report a spread of exactly 0.

    ``embedding_model`` and ``reranker_model`` select the components
    under test. The dense index directory is tagged with the embedding
    so that two embeddings can never share -- and silently corrupt --
    one persisted index.
    """
    chunks = build_chunks(dataset)
    all_doc_ids = sorted(dataset.corpus)
    index_root = Path(index_root)
    runs_dir = Path(runs_dir)
    embedding_tag = model_tag(embedding_model) or "hashing"

    if progress:
        progress(f"  chunked {len(dataset.corpus)} docs into {len(chunks)} chunks")

    sparse, sparse_seconds = build_sparse_index(chunks)
    if progress:
        progress(f"  sparse index built in {sparse_seconds:.1f}s")

    dense_configs = [c for c in configs if c in DENSE_CONFIGS]
    n_builds = max(repeats, 1) if dense_configs else 1
    # Shared across builds: embedding is deterministic, HNSW is not, and
    # only the latter is what the repeats measure.
    embedding_cache = UnboundedEmbeddingCache() if embedding_model else None

    per_config: dict[str, list[dict]] = {config: [] for config in configs}
    build_seconds: list[float] = []

    for build in range(n_builds):
        dense = None
        if dense_configs:
            dense, seconds, reused = build_dense_index(
                chunks,
                index_root / f"{dataset.name}_{embedding_tag}_b{build}",
                embedding_model=embedding_model,
                embedding_cache=embedding_cache,
            )
            build_seconds.append(seconds)
            if progress:
                how = "reused" if reused else f"built in {seconds:.1f}s"
                progress(f"  dense index #{build} {how}")

        for config in configs:
            if build > 0 and config not in DENSE_CONFIGS:
                continue  # deterministic: one observation is the whole story
            started = time.perf_counter()
            config_run = run_config(
                config,
                dataset,
                sparse,
                dense,
                all_doc_ids,
                seed=seed,
                reranker_model=reranker_model,
            )
            config_run.index_build_seconds = sparse_seconds + (
                build_seconds[-1] if build_seconds else 0.0
            )
            metrics = score_config(config_run, dataset, len(dataset.corpus))
            per_config[config].append(metrics)
            _persist_run(runs_dir, dataset, config, build, config_run)
            if progress:
                progress(
                    f"    {config:<12} ndcg@10={metrics['ndcg@10']:.4f} "
                    f"recall@10={metrics['recall@10']:.4f} "
                    f"({time.perf_counter() - started:.1f}s)"
                )

    scored = {
        config: aggregate_repeats(repeats_list)
        for config, repeats_list in per_config.items()
        if repeats_list
    }

    return {
        "dataset": dataset.profile(),
        "aliases": alias_report(dataset.qrels),
        "n_chunks": len(chunks),
        "seed": seed,
        "fetch_chunks": FETCH_CHUNKS,
        "report_k": list(REPORT_K),
        "dense_index_builds": n_builds,
        # Which components produced these numbers. Two snapshots are
        # only comparable when these agree, and a reader cannot tell
        # from the scores alone.
        "components": {
            "embedding_model": embedding_model or "hashing (offline stand-in)",
            "reranker_model": reranker_model or "tfidf",
            "stemmer": STEMMER_NAME,
            "single_chunk_ratio": SINGLE_CHUNK_RATIO,
            # How deep the reranker pool went. Two snapshots whose
            # rerank_candidates differ are not comparable on the
            # reranked configuration, and nothing in the scores says so.
            "rerank_candidates": get_config().rerank_candidates,
            "embedding_cache": embedding_cache.stats() if embedding_cache else None,
        },
        "configs": scored,
    }


def _persist_run(
    runs_dir: Path, dataset: BeirDataset, config: str, build: int, config_run: ConfigRun
) -> None:
    """Store the ranked results so scoring can be redone without retrieval."""
    atomic_write_json(
        runs_dir / dataset.name / f"{config}__build{build}.json",
        {
            "dataset": dataset.name,
            "split": dataset.split,
            "config": config,
            "build": build,
            "run": config_run.run,
            "confidence": config_run.confidence,
            "legacy_confidence": config_run.legacy_confidence,
            "query_latencies_ms": [round(v, 3) for v in config_run.query_latencies_ms],
        },
    )


def score_persisted_runs(
    runs_dir: Path, dataset: BeirDataset, corpus_size: int
) -> dict[str, object]:
    """Recompute every metric from stored runs. Performs no retrieval.

    This is the path that makes a scoring bug cheap: fix the metric, run
    this, and every number in the report is refreshed without rebuilding
    an index or issuing a single query.
    """
    directory = Path(runs_dir) / dataset.name
    per_config: dict[str, list[dict]] = {}
    for path in sorted(directory.glob("*__build*.json")):
        payload = read_json(path)
        if not payload:
            continue
        config_run = ConfigRun(
            config=payload["config"],
            run=payload["run"],
            confidence=payload.get("confidence", {}),
            legacy_confidence=payload.get("legacy_confidence", {}),
            index_build_seconds=0.0,
            query_latencies_ms=payload.get("query_latencies_ms", []),
        )
        per_config.setdefault(payload["config"], []).append(
            score_config(config_run, dataset, corpus_size)
        )
    return {
        config: aggregate_repeats(metrics) for config, metrics in per_config.items()
    }
