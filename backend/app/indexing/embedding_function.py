"""Embedding functions for ChromaDB: a real model, and an offline stand-in.

``SentenceTransformerEmbeddingFunction`` is the one that belongs in
production. It loads a genuine sentence embedding model (MiniLM by
default) and gives the dense leg actual semantic matching.

``HashingEmbeddingFunction`` is a bag-of-hashed-tokens stand-in. It
exists because Chroma's bundled default downloads an ONNX model on
first use, which violates the test suite's no-network constraint, and
because CI must not pull model weights on every run. It is NOT a
reasonable production default: measured on BEIR FiQA it scores 0.0179
nDCG@10, barely above a random ranking, because hashed token counts
carry no semantics at all -- a question and its answer share almost no
vocabulary.

``build_embedding_function`` picks between them from configuration, so
the choice is explicit and recorded rather than implicit.
"""

import hashlib
import math
import os

from chromadb.api.types import Documents
from chromadb.api.types import EmbeddingFunction as ChromaEmbeddingFunction
from chromadb.api.types import Embeddings

from app.indexing.tokenizer import tokenize
from app.utils.cache import MISSING
from app.utils.hashing import sha1_short

DEFAULT_DIMENSIONS = 256


class HashingEmbeddingFunction(ChromaEmbeddingFunction):
    """Bag-of-hashed-tokens embedding, L2-normalized. Accepts an optional
    cache layer so repeated text skips recomputation."""

    def __init__(self, dimensions: int = DEFAULT_DIMENSIONS, cache=None) -> None:
        self._dimensions = dimensions
        self._cache = cache

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed(text) for text in input]

    @classmethod
    def name(cls) -> str:
        return "autodocthinker-hashing-embedding"

    @staticmethod
    def build_from_config(config: dict) -> "HashingEmbeddingFunction":
        return HashingEmbeddingFunction(
            dimensions=config.get("dimensions", DEFAULT_DIMENSIONS)
        )

    def get_config(self) -> dict:
        return {"dimensions": self._dimensions}

    def _embed(self, text: str) -> list[float]:
        cache_key = None
        if self._cache is not None:
            normalized = " ".join(tokenize(text))
            cache_key = f"{sha1_short(normalized)}::{self.name()}::{self._dimensions}"
            cached = self._cache.get(cache_key)
            if cached is not MISSING:
                return cached

        vector = [0.0] * self._dimensions
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            vector[int(digest, 16) % self._dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        result = [v / norm for v in vector]

        if self._cache is not None:
            self._cache.set(cache_key, result)
        return result


class SentenceTransformerEmbeddingFunction(ChromaEmbeddingFunction):
    """Real dense embeddings from a sentence-transformers model.

    The model is loaded lazily on first use, not in __init__: importing
    this module must stay free of torch and of any network access, so
    that the test suite and CI keep working with no model present.
    """

    # Activation memory scales with the batch, and this ran on a machine
    # where a 32-wide batch asked for 12 MB and was refused. 16 keeps the
    # transient allocation small enough to survive a loaded desktop;
    # EMBEDDING_BATCH_SIZE raises it where memory is plentiful.
    DEFAULT_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))

    def __init__(
        self, model_name: str, cache=None, batch_size: int | None = None
    ) -> None:
        self._model_name = model_name
        self._cache = cache
        self._batch_size = batch_size or self.DEFAULT_BATCH_SIZE
        self._model = None

    @classmethod
    def name(cls) -> str:
        return "autodocthinker-sentence-transformer"

    def get_config(self) -> dict:
        return {"model_name": self._model_name}

    @staticmethod
    def build_from_config(config: dict) -> "SentenceTransformerEmbeddingFunction":
        return SentenceTransformerEmbeddingFunction(model_name=config["model_name"])

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def __call__(self, input: Documents) -> Embeddings:
        texts = list(input)
        if not texts:
            return []

        cached: dict[int, list[float]] = {}
        pending: list[int] = []
        keys: dict[int, str] = {}
        for position, text in enumerate(texts):
            if self._cache is None:
                pending.append(position)
                continue
            key = f"{sha1_short(text)}::{self.name()}::{self._model_name}"
            keys[position] = key
            hit = self._cache.get(key)
            if hit is MISSING:
                pending.append(position)
            else:
                cached[position] = hit

        if pending:
            model = self._load()
            vectors = model.encode(
                [texts[i] for i in pending],
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            for position, vector in zip(pending, vectors):
                value = [float(v) for v in vector]
                cached[position] = value
                if self._cache is not None:
                    self._cache.set(keys[position], value)

        return [cached[i] for i in range(len(texts))]


def build_embedding_function(model_name: str | None = None, cache=None):
    """Return the configured embedding function.

    ``model_name`` of None means the offline hashing stand-in. Callers
    that care which one they got should read ``.name()`` and record it:
    two indexes built with different embedding functions are not
    comparable, and nothing else in the system would notice.
    """
    if model_name:
        return SentenceTransformerEmbeddingFunction(model_name, cache=cache)
    return HashingEmbeddingFunction(cache=cache)
