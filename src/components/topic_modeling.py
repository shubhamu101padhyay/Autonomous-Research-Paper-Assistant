"""
src/components/topic_modeling.py
-----------------------------------
Phase 5 — Topic Modeling: BERTopic over the paper corpus.

What this module does
----------------------
1. Reads ``artifacts/processed_chunks/chunked_data.json`` (all text chunks).
2. Reuses the ALREADY-COMPUTED embeddings from
   ``artifacts/embeddings/embeddings_cache.pkl`` (produced by
   ``EmbeddingGeneratorPipeline``) instead of loading a sentence-transformer
   model again — this is the main reason this step stays cheap on a laptop:
   no second model load, no re-encoding of 800+ chunks.
3. Fits BERTopic on those chunks using the pre-computed embedding matrix
   (``embedding_model=None``, embeddings passed directly to
   ``fit_transform``).
4. Persists topic keywords + representative chunks to
   ``artifacts/topics/topic_model.json`` and a chunk->topic assignment map
   to ``artifacts/topics/chunk_topics.json``.

Design decisions
----------------
- **No duplicate embedding**: BERTopic normally loads its own
  sentence-transformer under the hood. We skip that entirely by handing it
  our cached 384-dim vectors — this is the single biggest lever for keeping
  this step laptop-friendly.
- **min_topic_size tuned down**: BERTopic's default assumes large corpora.
  With ~800 chunks from ~500 papers, ``min_topic_size=5`` avoids collapsing
  everything into one giant "outlier" topic (-1).
- **CPU-only**: UMAP + HDBSCAN (BERTopic's default dimensionality-reduction
  and clustering backends) both run on CPU without issue at this corpus
  size — no GPU assumption anywhere in this module.
- **Paper-level rollup**: topics are assigned per CHUNK, but the JSON output
  also aggregates a per-PAPER dominant topic, since "what topic is this
  paper about" is more useful for a UI than per-chunk topic IDs.

Usage (standalone)
-------------------
    python -m src.components.topic_modeling
"""

from __future__ import annotations

import json
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.exception import TopicModelingError
from src.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CHUNKS_JSON: Path = PROJECT_ROOT / "artifacts" / "processed_chunks" / "chunked_data.json"
EMBEDDINGS_CACHE: Path = PROJECT_ROOT / "artifacts" / "embeddings" / "embeddings_cache.pkl"
TOPICS_DIR: Path = PROJECT_ROOT / "artifacts" / "topics"
TOPIC_MODEL_JSON: Path = TOPICS_DIR / "topic_model.json"
CHUNK_TOPICS_JSON: Path = TOPICS_DIR / "chunk_topics.json"

# ---------------------------------------------------------------------------
# BERTopic config — tuned for a small (~800 chunk) academic-paper corpus
# ---------------------------------------------------------------------------
MIN_TOPIC_SIZE: int = 5
TOP_N_WORDS: int = 8
N_GRAM_RANGE: tuple[int, int] = (1, 2)


class TopicModelingPipeline:
    """Fit BERTopic over cached chunk embeddings and persist topic summaries.

    Parameters
    ----------
    chunks_path:
        Path to ``chunked_data.json``.
    embeddings_cache_path:
        Path to the pickled {chunk_id: embedding} cache produced by
        ``EmbeddingGeneratorPipeline``. Must already exist — this module
        deliberately does NOT compute embeddings itself.
    min_topic_size, top_n_words, n_gram_range:
        BERTopic tuning knobs.
    """

    def __init__(
        self,
        chunks_path: Path = CHUNKS_JSON,
        embeddings_cache_path: Path = EMBEDDINGS_CACHE,
        min_topic_size: int = MIN_TOPIC_SIZE,
        top_n_words: int = TOP_N_WORDS,
        n_gram_range: tuple[int, int] = N_GRAM_RANGE,
    ) -> None:
        self.chunks_path = chunks_path
        self.embeddings_cache_path = embeddings_cache_path
        self.min_topic_size = min_topic_size
        self.top_n_words = top_n_words
        self.n_gram_range = n_gram_range

        self._chunks: list[dict[str, Any]] = []
        self._topic_model = None

        logger.info(
            "TopicModelingPipeline init | chunks=%s | embeddings_cache=%s | "
            "min_topic_size=%d",
            self.chunks_path, self.embeddings_cache_path, self.min_topic_size,
        )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_chunks_and_embeddings(self) -> tuple[list[str], list[dict[str, Any]], Any]:
        import numpy as np

        if not self.chunks_path.exists():
            raise TopicModelingError(
                f"Chunked data not found at '{self.chunks_path}'. "
                "Run DataTransformationPipeline first."
            )
        if not self.embeddings_cache_path.exists():
            raise TopicModelingError(
                f"Embeddings cache not found at '{self.embeddings_cache_path}'. "
                "Run EmbeddingGeneratorPipeline first — topic_modeling.py "
                "reuses those embeddings instead of recomputing them."
            )

        chunks: list[dict[str, Any]] = json.loads(
            self.chunks_path.read_text(encoding="utf-8")
        )
        with self.embeddings_cache_path.open("rb") as f:
            embedding_cache: dict[str, list[float]] = pickle.load(f)

        # Only keep chunks that actually have a cached embedding, preserving
        # order so docs[i] <-> embeddings[i] <-> chunks_kept[i] stay aligned.
        docs: list[str] = []
        chunks_kept: list[dict[str, Any]] = []
        vectors: list[list[float]] = []

        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            if chunk_id in embedding_cache:
                docs.append(chunk["text"])
                chunks_kept.append(chunk)
                vectors.append(embedding_cache[chunk_id])

        if len(docs) < self.min_topic_size * 2:
            raise TopicModelingError(
                f"Only {len(docs)} chunks have cached embeddings — too few "
                f"to fit BERTopic with min_topic_size={self.min_topic_size}."
            )

        embeddings = np.asarray(vectors, dtype="float32")
        logger.info(
            "Loaded %d chunks with cached embeddings (dim=%d)",
            len(docs), embeddings.shape[1] if len(docs) else 0,
        )
        self._chunks = chunks_kept
        return docs, chunks_kept, embeddings

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Fit BERTopic on cached embeddings and persist results to disk.

        Returns
        -------
        dict
            Summary: num_chunks, num_topics, fit_seconds.
        """
        logger.info("=" * 60)
        logger.info("Topic Modeling (BERTopic) Pipeline — START")
        logger.info("=" * 60)

        docs, chunks_kept, embeddings = self._load_chunks_and_embeddings()

        try:
            from bertopic import BERTopic
        except ImportError as exc:
            raise TopicModelingError(
                "bertopic not installed. Run: pip install bertopic"
            ) from exc

        # embedding_model=None because we're passing precomputed embeddings
        # directly to fit_transform() below — BERTopic won't load its own
        # sentence-transformer model at all.
        self._topic_model = BERTopic(
            embedding_model=None,
            min_topic_size=self.min_topic_size,
            top_n_words=self.top_n_words,
            n_gram_range=self.n_gram_range,
            calculate_probabilities=False,
            verbose=False,
        )

        t0 = time.time()
        logger.info("Fitting BERTopic on %d chunks (using cached embeddings)...", len(docs))
        topics, _ = self._topic_model.fit_transform(docs, embeddings=embeddings)
        fit_seconds = time.time() - t0
        logger.info("BERTopic fit complete in %.2fs", fit_seconds)

        summary = self._persist_results(chunks_kept, topics)
        summary["fit_seconds"] = round(fit_seconds, 2)

        try:
            from src.components.experiment_tracker import mlflow_run
            with mlflow_run(
                run_name="bertopic_modeling",
                params={
                    "min_topic_size": self.min_topic_size,
                    "top_n_words": self.top_n_words,
                    "n_gram_range": str(self.n_gram_range),
                },
            ) as mlf:
                if mlf is not None:
                    mlf.log_metric("num_chunks", summary["num_chunks"])
                    mlf.log_metric("num_topics", summary["num_topics"])
                    mlf.log_metric("fit_seconds", summary["fit_seconds"])
        except Exception as exc:  # pragma: no cover - tracking is best-effort
            logger.warning("MLflow logging skipped: %s", exc)

        logger.info("=" * 60)
        logger.info("Topic Modeling Pipeline — DONE | %s", summary)
        logger.info("=" * 60)
        return summary

    def _persist_results(
        self, chunks_kept: list[dict[str, Any]], topics: list[int]
    ) -> dict[str, Any]:
        topic_info = self._topic_model.get_topic_info()

        # --- Per-topic keyword summary -----------------------------------
        topics_payload: list[dict[str, Any]] = []
        for _, row in topic_info.iterrows():
            topic_id = int(row["Topic"])
            if topic_id == -1:
                continue  # BERTopic's "outlier" bucket — not a real topic
            keywords = [word for word, _ in self._topic_model.get_topic(topic_id)]
            topics_payload.append(
                {
                    "topic_id": topic_id,
                    "count": int(row["Count"]),
                    "keywords": keywords,
                }
            )

        # --- Per-chunk assignment + per-paper rollup ----------------------
        chunk_topics: dict[str, int] = {}
        paper_topic_votes: dict[str, Counter] = {}
        paper_titles: dict[str, str] = {}

        for chunk, topic_id in zip(chunks_kept, topics):
            chunk_topics[chunk["chunk_id"]] = int(topic_id)
            arxiv_id = chunk["arxiv_id"]
            paper_titles[arxiv_id] = chunk["title"]
            paper_topic_votes.setdefault(arxiv_id, Counter())[int(topic_id)] += 1

        # Attach a couple of representative papers to each topic (highest
        # chunk-count vote for that topic among papers).
        for topic in topics_payload:
            reps = [
                {"arxiv_id": arxiv_id, "title": paper_titles[arxiv_id]}
                for arxiv_id, votes in paper_topic_votes.items()
                if votes.most_common(1)[0][0] == topic["topic_id"]
            ][:5]
            topic["representative_papers"] = reps

        TOPICS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            TOPIC_MODEL_JSON.write_text(
                json.dumps({"topics": topics_payload}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            CHUNK_TOPICS_JSON.write_text(
                json.dumps(chunk_topics, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            raise TopicModelingError(f"Failed to write topic outputs: {exc}") from exc

        logger.info(
            "Saved %d topics -> %s | %d chunk assignments -> %s",
            len(topics_payload), TOPIC_MODEL_JSON, len(chunk_topics), CHUNK_TOPICS_JSON,
        )

        return {
            "num_chunks": len(chunks_kept),
            "num_topics": len(topics_payload),
        }


# ---------------------------------------------------------------------------
# Read-only accessor for the API layer (does not require BERTopic installed
# at request time — it just reads the JSON this pipeline already wrote)
# ---------------------------------------------------------------------------

def get_topics() -> list[dict[str, Any]]:
    """Load previously computed topics for API/Streamlit consumption.

    Raises
    ------
    TopicModelingError
        If `python -m src.components.topic_modeling` hasn't been run yet.
    """
    if not TOPIC_MODEL_JSON.exists():
        raise TopicModelingError(
            f"No topic model found at '{TOPIC_MODEL_JSON}'. "
            "Run `python -m src.components.topic_modeling` first."
        )
    data = json.loads(TOPIC_MODEL_JSON.read_text(encoding="utf-8"))
    return data["topics"]


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pipeline = TopicModelingPipeline()
    summary = pipeline.run()
    print(f"\n[OK] Topic modeling complete: {summary}")