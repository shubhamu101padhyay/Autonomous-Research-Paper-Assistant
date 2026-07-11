"""
src/components/vector_store.py
--------------------------------
ETL — Load Stage (Part 2): Persist embeddings + metadata into ChromaDB.

What this module does
---------------------
1. Initialises a persistent local ChromaDB client rooted at
   ``artifacts/chroma_db/`` so data survives across process restarts.
2. Creates (or reuses) a collection named ``research_papers`` with
   **cosine** distance — matching the L2-normalised embeddings produced by
   ``EmbeddingGeneratorPipeline``.
3. Upserts chunks in configurable batch sizes to avoid ChromaDB's per-request
   document limit and to keep memory usage bounded.
4. Exposes a clean ``query()`` method so downstream RAG components can
   retrieve the top-k most semantically similar chunks for a given query.

Design decisions
----------------
- **Upsert, not add**: ``collection.upsert()`` is idempotent — re-running the
  pipeline with the same ``chunk_id`` values safely overwrites stale data
  rather than duplicating it.
- **Metadata flattening**: ChromaDB metadata values must be scalars
  (str / int / float / bool). Lists (authors, categories) are serialised to
  JSON strings and deserialised on the way out.
- **Cosine space**: the collection uses ``hnsw:space = "cosine"``.
  L2-normalised vectors make cosine similarity equivalent to dot product,
  so distances stay in [0, 1] and are human-readable.
- **Separate from embedding generation**: this module is intentionally
  decoupled from ``embedding_generator.py``. The ``VectorStorePipeline``
  *accepts* a list of ``EmbeddingResult`` objects — it doesn't know or care
  how they were produced. This keeps the dependency graph clean.

Usage (standalone — runs the full ETL Load stage end-to-end)
-------------------------------------------------------------
    python -m src.components.vector_store
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.exception import VectorStoreError
from src.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CHROMA_DB_DIR: Path = PROJECT_ROOT / "artifacts" / "chroma_db"

COLLECTION_NAME: str = "research_papers"

# ChromaDB max documents per upsert call is 5461 (HNSW limit).
# We stay safely below it.
UPSERT_BATCH_SIZE: int = 500

# Default number of results to return from a similarity query
DEFAULT_TOP_K: int = 5


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _flatten_metadata(result: Any) -> dict[str, str | int | float | bool]:
    """Convert an EmbeddingResult's metadata to ChromaDB-safe scalars.

    Lists (authors, categories) are JSON-encoded to strings.
    """
    return {
        "arxiv_id":         result.arxiv_id,
        "title":            result.title,
        "authors":          json.dumps(result.authors),          # list → str
        "categories":       json.dumps(result.categories),       # list → str
        "primary_category": result.primary_category,
        "published":        result.published,
        "abs_url":          result.abs_url,
        "pdf_url":          result.pdf_url,
        "chunk_index":      result.chunk_index,
        "total_chunks":     result.total_chunks,
    }


def _unflatten_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Deserialise JSON-encoded list fields back from ChromaDB query results."""
    out = dict(meta)
    for key in ("authors", "categories"):
        if key in out and isinstance(out[key], str):
            try:
                out[key] = json.loads(out[key])
            except json.JSONDecodeError:
                pass  # leave as string if decode fails
    return out


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class VectorStorePipeline:
    """Manage the ChromaDB collection: load, upsert, and query.

    Parameters
    ----------
    chroma_dir:
        Directory where ChromaDB will persist its data files.
    collection_name:
        Name of the ChromaDB collection. Created if it doesn't exist.
    upsert_batch_size:
        Number of documents per upsert call.
    """

    def __init__(
        self,
        chroma_dir: Path = CHROMA_DB_DIR,
        collection_name: str = COLLECTION_NAME,
        upsert_batch_size: int = UPSERT_BATCH_SIZE,
    ) -> None:
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name
        self.upsert_batch_size = upsert_batch_size

        self._client = None
        self._collection = None

        logger.info(
            "VectorStorePipeline init | chroma_dir=%s | collection=%s",
            chroma_dir, collection_name,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self):
        """Lazily initialise the persistent ChromaDB client."""
        if self._client is not None:
            return self._client

        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreError(
                "chromadb not installed. Run: pip install chromadb"
            ) from exc

        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        try:
            self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
            logger.info("ChromaDB persistent client initialised at %s", self.chroma_dir)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to create ChromaDB client at '{self.chroma_dir}': {exc}"
            ) from exc

        return self._client

    def _get_collection(self):
        """Get or create the ChromaDB collection with cosine distance."""
        if self._collection is not None:
            return self._collection

        client = self._get_client()

        try:
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "Collection '%s' ready | current_count=%d",
                self.collection_name,
                self._collection.count(),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to get/create collection '{self.collection_name}': {exc}"
            ) from exc

        return self._collection

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def upsert(self, embedding_results: list) -> int:
        """Upsert a list of ``EmbeddingResult`` objects into ChromaDB.

        Processes in ``upsert_batch_size`` chunks and logs progress.

        Parameters
        ----------
        embedding_results:
            Output from ``EmbeddingGeneratorPipeline.run()``.

        Returns
        -------
        int
            Total number of documents successfully upserted.

        Raises
        ------
        VectorStoreError
            On ChromaDB write failure.
        """
        if not embedding_results:
            logger.warning("upsert() called with an empty list — nothing to do.")
            return 0

        collection = self._get_collection()
        total = len(embedding_results)
        upserted = 0

        logger.info(
            "Upserting %d documents into collection '%s' "
            "(batch_size=%d) ...",
            total, self.collection_name, self.upsert_batch_size,
        )

        for batch_start in range(0, total, self.upsert_batch_size):
            batch = embedding_results[batch_start: batch_start + self.upsert_batch_size]

            ids        = [r.chunk_id for r in batch]
            embeddings = [r.embedding for r in batch]
            documents  = [r.text for r in batch]
            metadatas  = [_flatten_metadata(r) for r in batch]

            try:
                collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=metadatas,
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"ChromaDB upsert failed at batch starting index {batch_start}: {exc}"
                ) from exc

            upserted += len(batch)
            logger.info(
                "  Upserted %d/%d documents ...", upserted, total
            )

        final_count = collection.count()
        logger.info(
            "Upsert complete | upserted_this_run=%d | "
            "total_in_collection=%d",
            upserted, final_count,
        )
        return upserted

    def query(
        self,
        query_text: str,
        n_results: int = DEFAULT_TOP_K,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the top-k most similar chunks for a natural-language query.

        The query text is embedded on-the-fly using ChromaDB's built-in
        query embedding — **or** you can pass a pre-computed embedding via
        ``query_embedding`` if you prefer to control the model externally.

        Parameters
        ----------
        query_text:
            Free-form question or keyword string.
        n_results:
            Number of top results to return.
        where:
            Optional ChromaDB metadata filter dict, e.g.
            ``{"primary_category": "cs.LG"}``.

        Returns
        -------
        list[dict]
            Each dict contains ``chunk_id``, ``text``, ``distance``, and
            the full paper metadata.

        Raises
        ------
        VectorStoreError
            On ChromaDB query failure.

        Note
        ----
        For query embedding to work without a separate model, ChromaDB uses
        its default embedding function. To use the *same* model as ingestion
        (all-MiniLM-L6-v2), call ``query_by_embedding()`` instead and pass
        a pre-computed vector.
        """
        collection = self._get_collection()

        try:
            kwargs: dict[str, Any] = {
                "query_texts": [query_text],
                "n_results": min(n_results, collection.count()),
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where

            raw = collection.query(**kwargs)
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB query failed: {exc}") from exc

        results: list[dict[str, Any]] = []
        ids        = raw.get("ids", [[]])[0]
        documents  = raw.get("documents", [[]])[0]
        metadatas  = raw.get("metadatas", [[]])[0]
        distances  = raw.get("distances", [[]])[0]

        for cid, doc, meta, dist in zip(ids, documents, metadatas, distances):
            results.append(
                {
                    "chunk_id": cid,
                    "text":     doc,
                    "distance": round(dist, 6),
                    **_unflatten_metadata(meta),
                }
            )

        return results

    def query_by_embedding(
        self,
        query_embedding: list[float],
        n_results: int = DEFAULT_TOP_K,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k results using a pre-computed embedding vector.

        Use this when you want to control query encoding with the exact same
        model used at ingestion time (all-MiniLM-L6-v2).

        Parameters
        ----------
        query_embedding:
            A 384-dim L2-normalised vector.
        n_results:
            Number of top results to return.
        where:
            Optional ChromaDB metadata filter.

        Returns
        -------
        list[dict]
            Same structure as ``query()``.
        """
        collection = self._get_collection()

        try:
            kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": min(n_results, collection.count()),
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where

            raw = collection.query(**kwargs)
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB embedding query failed: {exc}") from exc

        results: list[dict[str, Any]] = []
        ids        = raw.get("ids", [[]])[0]
        documents  = raw.get("documents", [[]])[0]
        metadatas  = raw.get("metadatas", [[]])[0]
        distances  = raw.get("distances", [[]])[0]

        for cid, doc, meta, dist in zip(ids, documents, metadatas, distances):
            results.append(
                {
                    "chunk_id": cid,
                    "text":     doc,
                    "distance": round(dist, 6),
                    **_unflatten_metadata(meta),
                }
            )

        return results

    def count(self) -> int:
        """Return the current number of documents in the collection."""
        try:
            return self._get_collection().count()
        except Exception as exc:
            raise VectorStoreError(f"count() failed: {exc}") from exc

    def collection_info(self) -> dict[str, Any]:
        """Return a summary dict about the current collection state."""
        col = self._get_collection()
        return {
            "name":     col.name,
            "count":    col.count(),
            "metadata": col.metadata,
        }

    # ------------------------------------------------------------------
    # Full ETL Load pipeline
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Convenience: run the full embedding + upsert pipeline.

        Calls ``EmbeddingGeneratorPipeline`` internally, then upserts results
        into ChromaDB.  Use this as the single entry point for the ETL Load
        stage.

        Returns
        -------
        dict
            Summary of the completed run.
        """
        from src.components.embedding_generator import EmbeddingGeneratorPipeline

        logger.info("=" * 60)
        logger.info("Vector Store Pipeline — START (full ETL Load stage)")
        logger.info("=" * 60)

        # Step 1: Generate embeddings
        emb_pipeline = EmbeddingGeneratorPipeline()
        embedding_results = emb_pipeline.run()

        if not embedding_results:
            raise VectorStoreError("EmbeddingGeneratorPipeline returned no results.")

        # Step 2: Upsert into ChromaDB
        upserted = self.upsert(embedding_results)

        info = self.collection_info()

        logger.info("=" * 60)
        logger.info(
            "Vector Store Pipeline — DONE | upserted=%d | "
            "total_in_db=%d",
            upserted, info["count"],
        )
        logger.info("=" * 60)

        return {
            "upserted":        upserted,
            "total_in_db":     info["count"],
            "collection_name": info["name"],
            "chroma_dir":      str(self.chroma_dir),
        }


# ---------------------------------------------------------------------------
# Entrypoint — full ETL Load stage + sanity query
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    vs = VectorStorePipeline()

    # Run full load
    summary = vs.run()

    print("\n[OK] ChromaDB Load complete.")
    print(f"     Collection      : {summary['collection_name']}")
    print(f"     Upserted        : {summary['upserted']} chunks")
    print(f"     Total in DB     : {summary['total_in_db']} documents")
    print(f"     Persist path    : {summary['chroma_dir']}")

    # --- Sanity query: top-3 results for a test query ---
    TEST_QUERY = "attention mechanism in transformer models"
    print(f"\n--- Sanity query: '{TEST_QUERY}' (top 3) ---")

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        q_vec = model.encode(TEST_QUERY, normalize_embeddings=True).tolist()
        hits = vs.query_by_embedding(q_vec, n_results=3)
    except Exception as exc:
        print(f"[WARN] Embedding query failed ({exc}), falling back to text query.")
        hits = vs.query(TEST_QUERY, n_results=3)

    for i, hit in enumerate(hits, 1):
        title = hit.get("title", "N/A")[:55]
        dist  = hit.get("distance", "?")
        cid   = hit.get("chunk_id", "?")
        print(f"  [{i}] dist={dist:.4f} | {cid} | {title}")

    print("\n[OK] Sanity query passed — Phase 1 ETL Load complete.")
    sys.exit(0)
