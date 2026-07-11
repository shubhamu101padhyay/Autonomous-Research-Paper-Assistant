"""
src/components/embedding_generator.py
--------------------------------------
ETL — Load Stage (Part 1): Generate vector embeddings for all text chunks.

What this module does
---------------------
1. Reads ``artifacts/processed_chunks/chunked_data.json`` (output of
   ``DataTransformationPipeline``).
2. Loads the ``sentence-transformers/all-MiniLM-L6-v2`` model — a 22M-parameter
   model that produces 384-dimensional embeddings and runs comfortably on CPU.
3. Encodes chunks in configurable mini-batches to avoid OOM on low-memory
   laptops; logs progress every batch.
4. Returns ``EmbeddingResult`` objects that pair each chunk record with its
   dense vector and are consumed directly by ``VectorStorePipeline``.

Design decisions
----------------
- **Batched encoding**: ``SentenceTransformer.encode()`` accepts a list of
  strings and processes them in internal mini-batches via the ``batch_size``
  parameter. We wrap this in outer "progress batches" just for logging.
- **Normalize embeddings**: ``normalize_embeddings=True`` makes cosine
  similarity reducible to a simple dot product — required for ChromaDB's
  cosine space setting.
- **No GPU assumed**: ``device="cpu"`` by default; override via the ``device``
  constructor arg if a CUDA GPU is available.
- **Pickle cache**: embeddings are optionally cached to
  ``artifacts/embeddings/embeddings_cache.pkl`` so reruns skip recomputation.

Usage (standalone)
------------------
    python -m src.components.embedding_generator
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.exception import EmbeddingError
from src.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CHUNKS_JSON: Path = PROJECT_ROOT / "artifacts" / "processed_chunks" / "chunked_data.json"
EMBEDDINGS_DIR: Path = PROJECT_ROOT / "artifacts" / "embeddings"
EMBEDDINGS_CACHE: Path = EMBEDDINGS_DIR / "embeddings_cache.pkl"

# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------
DEFAULT_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384          # output dimension for all-MiniLM-L6-v2
ENCODE_BATCH_SIZE: int = 64       # sentences per SentenceTransformer.encode() call
PROGRESS_LOG_EVERY: int = 5       # log progress every N outer batches


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingResult:
    """Pairing of a chunk record with its vector embedding."""

    chunk_id: str
    arxiv_id: str
    title: str
    authors: list[str]
    categories: list[str]
    primary_category: str
    published: str
    abs_url: str
    pdf_url: str
    chunk_index: int
    total_chunks: int
    text: str
    embedding: list[float] = field(default_factory=list)   # 384-dim vector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_chunks(path: Path) -> list[dict[str, Any]]:
    """Read and validate the chunked_data.json file.

    Raises
    ------
    EmbeddingError
        If the file is missing, malformed, or empty.
    """
    if not path.exists():
        raise EmbeddingError(
            f"Chunked data not found at '{path}'. "
            "Run DataTransformationPipeline first."
        )
    try:
        data: list[dict] = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise EmbeddingError(f"Cannot read '{path}': {exc}") from exc

    if not data:
        raise EmbeddingError(f"'{path}' is empty — nothing to embed.")

    logger.info("Loaded %d chunks from %s", len(data), path)
    return data


def _load_model(model_name: str, device: str):
    """Load the SentenceTransformer model, raising EmbeddingError on failure."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "sentence-transformers not installed. Run: pip install sentence-transformers"
        ) from exc

    logger.info("Loading embedding model '%s' on device='%s' ...", model_name, device)
    t0 = time.time()
    try:
        model = SentenceTransformer(model_name, device=device)
    except Exception as exc:
        raise EmbeddingError(f"Failed to load model '{model_name}': {exc}") from exc

    logger.info("Model loaded in %.1fs", time.time() - t0)
    return model


def _load_cache(cache_path: Path) -> dict[str, list[float]] | None:
    """Load embedding cache from disk. Returns None if cache doesn't exist."""
    if not cache_path.exists():
        return None
    try:
        with cache_path.open("rb") as f:
            cache: dict[str, list[float]] = pickle.load(f)
        logger.info("Loaded embedding cache: %d entries from %s", len(cache), cache_path)
        return cache
    except Exception as exc:
        logger.warning("Could not load embedding cache (%s) — will recompute.", exc)
        return None


def _save_cache(cache: dict[str, list[float]], cache_path: Path) -> None:
    """Persist the embedding cache to disk."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with cache_path.open("wb") as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved embedding cache: %d entries → %s", len(cache), cache_path)
    except Exception as exc:
        logger.warning("Could not save embedding cache: %s", exc)


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class EmbeddingGeneratorPipeline:
    """Encode all text chunks into dense vector embeddings.

    Parameters
    ----------
    chunks_path:
        Path to ``chunked_data.json``.
    model_name:
        HuggingFace model identifier for SentenceTransformer.
    device:
        Pytorch device string — ``"cpu"`` or ``"cuda"``.
    batch_size:
        Number of texts per ``SentenceTransformer.encode()`` call.
    use_cache:
        If True, previously computed embeddings are loaded from disk and
        only new/missing chunk_ids are recomputed.
    """

    def __init__(
        self,
        chunks_path: Path = CHUNKS_JSON,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        batch_size: int = ENCODE_BATCH_SIZE,
        use_cache: bool = True,
    ) -> None:
        self.chunks_path = chunks_path
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.use_cache = use_cache

        logger.info(
            "EmbeddingGeneratorPipeline init | model=%s | device=%s | "
            "batch_size=%d | use_cache=%s",
            model_name, device, batch_size, use_cache,
        )

    # ------------------------------------------------------------------
    def run(self) -> list[EmbeddingResult]:
        """Execute the full embedding generation pipeline.

        Returns
        -------
        list[EmbeddingResult]
            One result per chunk, each containing the original metadata
            and its 384-dim normalized embedding vector.

        Raises
        ------
        EmbeddingError
            On model load failure, encode error, or I/O errors.
        """
        logger.info("=" * 60)
        logger.info("Embedding Generator Pipeline — START")
        logger.info("=" * 60)

        # 1. Load chunks
        chunks: list[dict] = _load_chunks(self.chunks_path)

        # 2. Load cache (optional)
        cache: dict[str, list[float]] = {}
        if self.use_cache:
            loaded = _load_cache(EMBEDDINGS_CACHE)
            if loaded:
                cache = loaded

        # 3. Identify which chunks actually need encoding
        to_encode_ids = [c["chunk_id"] for c in chunks if c["chunk_id"] not in cache]
        to_encode_texts = [c["text"] for c in chunks if c["chunk_id"] not in cache]
        cached_count = len(chunks) - len(to_encode_ids)

        logger.info(
            "Chunks total=%d | from_cache=%d | to_encode=%d",
            len(chunks), cached_count, len(to_encode_ids),
        )

        # 4. Encode only what's needed
        if to_encode_texts:
            model = _load_model(self.model_name, self.device)
            try:
                t0 = time.time()
                logger.info(
                    "Encoding %d chunks (batch_size=%d) ...",
                    len(to_encode_texts), self.batch_size,
                )

                import numpy as np  # numpy is a transitive dep of sentence-transformers

                vectors = model.encode(
                    to_encode_texts,
                    batch_size=self.batch_size,
                    normalize_embeddings=True,   # L2-normalize → cosine via dot product
                    show_progress_bar=False,     # use our own logging instead
                    convert_to_numpy=True,
                )

                elapsed = time.time() - t0
                logger.info(
                    "Encoding complete in %.1fs (%.1f chunks/sec) | "
                    "embedding shape: %s",
                    elapsed,
                    len(to_encode_texts) / elapsed if elapsed > 0 else 0,
                    vectors.shape,
                )

                # Update cache
                for chunk_id, vec in zip(to_encode_ids, vectors):
                    cache[chunk_id] = vec.tolist()

            except Exception as exc:
                raise EmbeddingError(
                    f"SentenceTransformer.encode() failed: {exc}"
                ) from exc

            # 5. Persist updated cache
            if self.use_cache:
                _save_cache(cache, EMBEDDINGS_CACHE)

        # 6. Assemble EmbeddingResult objects in original chunk order
        results: list[EmbeddingResult] = []
        missing_count = 0

        for chunk in chunks:
            cid = chunk["chunk_id"]
            vec = cache.get(cid)

            if vec is None:
                logger.warning("No embedding found for chunk_id='%s' — skipping.", cid)
                missing_count += 1
                continue

            results.append(
                EmbeddingResult(
                    chunk_id=cid,
                    arxiv_id=chunk.get("arxiv_id", ""),
                    title=chunk.get("title", ""),
                    authors=chunk.get("authors", []),
                    categories=chunk.get("categories", []),
                    primary_category=chunk.get("primary_category", ""),
                    published=chunk.get("published", ""),
                    abs_url=chunk.get("abs_url", ""),
                    pdf_url=chunk.get("pdf_url", ""),
                    chunk_index=chunk.get("chunk_index", 0),
                    total_chunks=chunk.get("total_chunks", 1),
                    text=chunk.get("text", ""),
                    embedding=vec,
                )
            )

        logger.info("=" * 60)
        logger.info(
            "Embedding Generator Pipeline — DONE | "
            "results=%d | skipped=%d",
            len(results), missing_count,
        )
        logger.info("=" * 60)

        return results


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pipeline = EmbeddingGeneratorPipeline()
    results = pipeline.run()

    if results:
        sample = results[0]
        print(f"\n[OK] Generated {len(results)} embeddings.")
        print(f"     Sample chunk_id : {sample.chunk_id}")
        print(f"     Embedding dim   : {len(sample.embedding)}")
        print(f"     First 5 values  : {[round(v, 4) for v in sample.embedding[:5]]}")
    else:
        print("[WARN] No embeddings were generated.")
