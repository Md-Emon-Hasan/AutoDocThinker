"""Tests for choosing between the real models and the offline stand-ins.

Two properties matter here and neither is about quality:

1. Importing these modules must not require torch, sentence-transformers
   or a network. The whole test suite and CI depend on that, which is why
   models load lazily inside the call rather than in ``__init__``.

2. Which component was used must be *reportable*. Two indexes built with
   different embedding functions are not comparable and nothing else in
   the system would notice, so the choice has to be visible.
"""

from app.indexing.chroma_store import ChromaStore
from app.indexing.embedding_function import (
    HashingEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
    build_embedding_function,
)
from app.ingestion.document import Document
from app.retrieval.reranker import CrossEncoderReranker, build_reranker
from app.retrieval.service import RetrievalService


class TestEmbeddingSelection:
    def test_no_model_name_gives_the_offline_stand_in(self):
        assert isinstance(build_embedding_function(None), HashingEmbeddingFunction)

    def test_empty_model_name_gives_the_offline_stand_in(self):
        assert isinstance(build_embedding_function(""), HashingEmbeddingFunction)

    def test_a_model_name_gives_the_real_embedding(self):
        built = build_embedding_function("sentence-transformers/all-MiniLM-L6-v2")
        assert isinstance(built, SentenceTransformerEmbeddingFunction)

    def test_the_two_report_different_names(self):
        """A collection records its embedding function name; if both
        reported the same, an index built with one could be silently
        reused by the other."""
        assert (
            build_embedding_function(None).name()
            != build_embedding_function("any/model").name()
        )

    def test_constructing_the_real_one_loads_no_model(self):
        """Lazy by design: constructing must stay free of torch and
        network so CI can import this module with neither."""
        built = build_embedding_function("definitely-not-a-real-model-id")
        assert built._model is None

    def test_config_round_trips(self):
        built = SentenceTransformerEmbeddingFunction("some/model")
        rebuilt = SentenceTransformerEmbeddingFunction.build_from_config(
            built.get_config()
        )
        assert rebuilt.get_config() == built.get_config()

    def test_hashing_function_still_embeds(self):
        vectors = build_embedding_function(None)(["alpha beta", "gamma"])
        assert len(vectors) == 2
        assert all(len(v) > 0 for v in vectors)


class TestRerankerSelection:
    def test_no_model_name_gives_the_tfidf_reranker(self):
        docs = [
            Document("alpha beta", {"chunk_id": "a"}),
            Document("zeta eta", {"chunk_id": "b"}),
        ]
        ranked = build_reranker(None)("alpha", docs, 2)
        assert [d.metadata["chunk_id"] for d in ranked] == ["a", "b"]

    def test_a_model_name_gives_the_cross_encoder(self):
        reranker = build_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
        assert reranker.__self__.__class__ is CrossEncoderReranker

    def test_constructing_the_cross_encoder_loads_no_model(self):
        assert CrossEncoderReranker("definitely-not-a-real-model-id")._model is None

    def test_cross_encoder_short_circuits_on_no_documents(self):
        """Must not touch the model to rerank nothing."""
        assert CrossEncoderReranker("not-a-real-model").rerank("q", [], 5) == []

    def test_tfidf_path_still_respects_the_limit(self):
        docs = [Document(f"alpha {i}", {"chunk_id": str(i)}) for i in range(10)]
        assert len(build_reranker(None)("alpha", docs, 3)) == 3


class TestComponentsAreReportable:
    def test_store_reports_its_embedding(self, tmp_path):
        store = ChromaStore(
            domain="t", persist_directory=tmp_path, embedding_model=None
        )
        assert store.embedding_name == HashingEmbeddingFunction.name()

    def test_store_reports_a_real_embedding(self, tmp_path):
        store = ChromaStore(
            domain="t", persist_directory=tmp_path, embedding_model="some/model"
        )
        assert store.embedding_name == SentenceTransformerEmbeddingFunction.name()

    def test_service_reports_its_reranker(self, populated_index):
        assert RetrievalService(populated_index, reranker_model=None).reranker_name == (
            "tfidf"
        )

    def test_service_reports_a_real_reranker(self, populated_index):
        service = RetrievalService(populated_index, reranker_model="cross/encoder")
        assert service.reranker_name == "cross/encoder"

    def test_service_builds_its_reranker_only_when_retrieving(self, populated_index):
        service = RetrievalService(populated_index, reranker_model=None)
        assert service._reranker is None
        service.retrieve("alpha", 2)
        assert service._reranker is not None


class TestOfflineSafety:
    def test_modules_import_without_sentence_transformers(self):
        """The import graph must stay clean even when the package is
        missing; only the call path may need it."""
        assert "sentence_transformers" not in _imports_of(
            "app.indexing.embedding_function"
        )
        assert "sentence_transformers" not in _imports_of("app.retrieval.reranker")

    def test_torch_is_not_a_top_level_import(self):
        assert "torch" not in _imports_of("app.indexing.embedding_function")
        assert "torch" not in _imports_of("app.retrieval.reranker")


def _imports_of(module_name: str) -> set[str]:
    """Top-level imports recorded for a module, as seen from its source."""
    import ast
    import importlib.util

    spec = importlib.util.find_spec(module_name)
    with open(spec.origin, encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and node.col_offset == 0:
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.col_offset == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


class TestRerankCandidateDepth:
    """How many candidates reach the reranker is paid for linearly in
    cross-encoder inference, so the cap matters -- but it must never
    starve a caller who asked for more results than the cap."""

    def _service(self, index, cap):
        service = RetrievalService(index, reranker_model=None)
        service.rerank_candidates = cap
        return service

    def test_small_k_keeps_the_historical_three_times_over_fetch(self, populated_index):
        service = self._service(populated_index, cap=50)
        seen = {}

        def spy(query, docs, limit):
            seen["limit"] = limit
            return docs[:limit]

        service._reranker = spy
        service.retrieve("alpha", 5)
        assert seen["limit"] == 5

    def test_the_pool_is_capped(self, populated_index):
        service = self._service(populated_index, cap=50)
        captured = {}

        def spy(query, docs, limit):
            captured["pool"] = len(docs)
            return docs[:limit]

        service.index = _FakeIndex(200)
        service._reranker = spy
        service.retrieve("alpha", 50)
        assert captured["pool"] <= 50

    def test_cap_never_goes_below_k(self, populated_index):
        service = self._service(populated_index, cap=10)
        captured = {}

        def spy(query, docs, limit):
            captured["pool"] = len(docs)
            return docs[:limit]

        service.index = _FakeIndex(200)
        service._reranker = spy
        service.retrieve("alpha", 100)
        assert captured["pool"] >= 100


class _FakeIndex:
    """An index that always returns as many documents as asked for."""

    def __init__(self, available: int) -> None:
        self.available = available

    def search(self, query, k, metadata_filter=None):
        return [
            Document(f"alpha doc {i}", {"chunk_id": f"c{i}"})
            for i in range(min(k, self.available))
        ]
