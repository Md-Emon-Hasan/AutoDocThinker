from app.ingestion.document import Document

# A document shorter than this many times the window size is indexed
# whole rather than cut into overlapping windows.
#
# Splitting a document fragments its term statistics: a query whose
# words fall on both sides of a cut scores poorly on each half, and no
# amount of reranking recovers what retrieval never surfaced. Measured
# on SciFact (held-out train split, 809 queries), raising this threshold
# moved BM25 nDCG@10 from 0.4364 to 0.6963 -- the single largest effect
# found anywhere in the retrieval stack.
#
# 3x the window (3000 characters at the default 1000) is where that
# curve flattens: 4000 bought a further +0.0009 while making every
# retrieved chunk longer, and chunk length is what a generation step
# pays for in tokens. Expressed as a ratio rather than an absolute so
# that a caller who asks for small chunks still gets small chunks --
# an absolute floor would silently override an explicit chunk_size.
# Documents above the threshold are still windowed exactly as before,
# because a long contract or report genuinely needs to be addressable
# in parts.
SINGLE_CHUNK_RATIO = 3.0


class ChunkOptimizer:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        single_chunk_ratio: float = SINGLE_CHUNK_RATIO,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.single_chunk_ratio = single_chunk_ratio

    def _window_size(self, file_type: str) -> int:
        if file_type == "pdf":
            return 1200
        if file_type == "url":
            return 800
        return self.chunk_size

    def split(self, documents: list[Document], file_type: str) -> list[Document]:
        size = self._window_size(file_type)
        overlap = min(self.chunk_overlap, max(size // 4, 0))
        chunks: list[Document] = []
        for doc in documents:
            text = doc.page_content.strip()
            if not text:
                continue
            for piece in self._pieces(text, size, overlap):
                meta = {**doc.metadata, "chunk_index": len(chunks)}
                chunks.append(Document(piece, meta))
        return chunks

    def _pieces(self, text: str, size: int, overlap: int) -> list[str]:
        if len(text) <= max(size * self.single_chunk_ratio, size):
            return [text]
        step = max(size - overlap, 1)
        pieces: list[str] = []
        for start in range(0, len(text), step):
            piece = text[start : start + size].strip()
            if piece:
                pieces.append(piece)
            if start + size >= len(text):
                break
        return pieces
