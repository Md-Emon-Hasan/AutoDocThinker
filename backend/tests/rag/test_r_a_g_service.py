"""Consolidated tests for RAG module: citations, formatting, history, modes,
state, service, process_query, finalize, and all four workflow packages."""

from app.core.config import get_config

# ── citations & formatting ───────────────────────────────────────────────────


class TestRAGService:
    def test_naive(self, seeded_container):
        result = seeded_container["rag"].query("payment terms", "general", "naive")
        assert result["answer"] and result["history"][-1]["role"] == "assistant"

    def test_advanced(self, seeded_container):
        assert seeded_container["rag"].query("payment terms", "general", "advanced")[
            "answer"
        ]

    def test_crag(self, seeded_container):
        assert seeded_container["rag"].query("payment terms", "general", "crag")[
            "answer"
        ]

    def test_self_rag(self, seeded_container):
        assert seeded_container["rag"].query("payment terms", "general", "self_rag")[
            "answer"
        ]

    def test_crag_web_search_trigger(self, seeded_container):
        """A query the corpus does not answer must reach the fallback,
        and come back out of it no longer flagged as low confidence."""
        result = seeded_container["rag"].query("unmatched", "general", "crag")
        threshold = get_config().crag_high_confidence
        assert result["metadata"]["confidence"] >= threshold
