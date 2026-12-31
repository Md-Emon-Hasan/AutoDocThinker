"""Consolidated tests for the ingestion module: document, loaders, chunk_optimizer,
document_processor, file_validation, metadata, source_id, supported_types, service."""

from app.ingestion.chunk_optimizer import ChunkOptimizer
from app.ingestion.document import Document
from app.ingestion.document_processor import DocumentProcessor


class TestChunkOptimizer:
    def test_splits_large_document(self, tmp_path):
        source = tmp_path / "note.txt"
        source.write_text("alpha beta gamma " * 80, encoding="utf-8")
        docs = DocumentProcessor().load(str(source), "txt")
        chunks = ChunkOptimizer(chunk_size=40, chunk_overlap=10).split(docs, "txt")
        assert len(chunks) > 1

    def test_empty_returns_no_chunks(self):
        assert ChunkOptimizer().split([Document("   ")], "url") == []

    def test_pdf_chunk_size(self):
        chunks = ChunkOptimizer().split([Document("pdf text")], "pdf")
        assert chunks[0].page_content == "pdf text"

    def test_url_chunk_size(self):
        chunks = ChunkOptimizer().split([Document("url text content")], "url")
        assert chunks[0].page_content == "url text content"


class TestSingleChunkThreshold:
    """A document is only split when it is genuinely long.

    Splitting fragments term statistics: a query whose words land on
    both sides of a cut scores poorly on each half. Measured on SciFact
    train this was worth +0.26 nDCG@10, the largest single effect in
    the retrieval stack.
    """

    def test_a_document_just_over_the_window_is_kept_whole(self):
        # 1300 chars with a 1000-char window: previously two chunks.
        text = "word " * 260
        chunks = ChunkOptimizer().split([Document(text)], "txt")
        assert len(chunks) == 1

    def test_a_genuinely_long_document_is_still_split(self):
        text = "word " * 2000  # 10,000 chars, well past 3x the window
        chunks = ChunkOptimizer().split([Document(text)], "txt")
        assert len(chunks) > 1

    def test_the_threshold_follows_the_window_size(self):
        """An explicit small chunk_size must still produce small chunks;
        an absolute floor would silently override the caller."""
        text = "word " * 100  # 500 chars
        small = ChunkOptimizer(chunk_size=40, chunk_overlap=10).split(
            [Document(text)], "txt"
        )
        default = ChunkOptimizer().split([Document(text)], "txt")
        assert len(small) > 1
        assert len(default) == 1

    def test_ratio_is_configurable(self):
        text = "word " * 400  # 2000 chars
        assert (
            len(ChunkOptimizer(single_chunk_ratio=1.0).split([Document(text)], "txt"))
            > 1
        )
        assert (
            len(ChunkOptimizer(single_chunk_ratio=5.0).split([Document(text)], "txt"))
            == 1
        )

    def test_split_documents_keep_their_metadata(self):
        text = "word " * 2000
        chunks = ChunkOptimizer().split([Document(text, {"source_id": "s1"})], "txt")
        assert all(c.metadata["source_id"] == "s1" for c in chunks)
        assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))

    def test_no_content_is_lost_when_splitting(self):
        text = "".join(f"{i:04d}" for i in range(2000))  # 8000 chars
        chunks = ChunkOptimizer().split([Document(text)], "txt")
        assert chunks[0].page_content.startswith(text[:50])
        assert chunks[-1].page_content.endswith(text[-50:])

    def test_pdf_window_gets_a_proportionally_larger_threshold(self):
        text = "word " * 700  # 3500 chars: under 3x1200, over 3x1000
        assert len(ChunkOptimizer().split([Document(text)], "pdf")) == 1
        assert len(ChunkOptimizer().split([Document(text)], "txt")) > 1
