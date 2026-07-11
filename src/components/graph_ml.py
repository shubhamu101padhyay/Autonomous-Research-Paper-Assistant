"""
src/components/graph_ml.py
----------------------------
Phase 5 — Graph ML: Node2Vec embeddings over the Knowledge Graph.

What this module does
----------------------
1. Reads ``artifacts/kg_exports/graph_data.json`` (output of
   ``RelationExtractorPipeline`` / already imported into Neo4j by
   ``knowledge_graph.py``). We read the JSON export directly rather than
   querying live Neo4j, so this can run even when the Neo4j container isn't
   up — it's the same data, just cheaper to access.
2. Builds an undirected ``networkx`` graph from the nodes/edges, weighting
   edges by their extraction ``confidence``.
3. Runs Node2Vec (biased random walks + Word2Vec) to learn a dense vector
   per node — papers, authors, methods, datasets, concepts all land in the
   same embedding space.
4. Exposes ``get_related_papers(arxiv_id, top_k)`` — given a paper, return
   the most similar other PAPER nodes by cosine similarity in embedding
   space. This is what powers the `/api/related/{arxiv_id}` endpoint.

Design decisions
----------------
- **CPU-only, tiny graph**: with ~130 nodes / ~130 edges this trains in
  seconds. ``workers=1`` is used deliberately — node2vec's multiprocessing
  random-walk generation has more overhead than benefit at this graph size
  and avoids multiprocessing quirks on Windows/low-core laptops.
- **Filtered similarity search**: Node2Vec embeds ALL entity types (papers,
  authors, methods, datasets, concepts) in one space. When recommending
  "related papers" we filter ``model.wv.most_similar`` results down to
  PAPER-type nodes only, otherwise you'd get an author or a dataset name
  back instead of a paper.
- **Cached**: embeddings are pickled to ``artifacts/graph_ml/`` so the API
  layer can load them at startup without retraining Node2Vec on every
  process boot.
- **Optional MLflow logging**: if ``src.components.experiment_tracker`` is
  importable, the run's parameters (dimensions, walk_length, num_walks) and
  a couple of metrics (node/edge counts, train time) are logged. If MLflow
  isn't installed, this is a no-op — it will never break the pipeline.

Usage (standalone)
-------------------
    python -m src.components.graph_ml                       # train + cache
    python -m src.components.graph_ml --query 2607.08757    # show related papers
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

from src.exception import GraphMLError
from src.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
GRAPH_JSON_PATH: Path = PROJECT_ROOT / "artifacts" / "kg_exports" / "graph_data.json"
GRAPH_ML_DIR: Path = PROJECT_ROOT / "artifacts" / "graph_ml"
EMBEDDINGS_CACHE_PATH: Path = GRAPH_ML_DIR / "node_embeddings.pkl"

# ---------------------------------------------------------------------------
# Node2Vec hyperparameters — deliberately small; this graph has ~130 nodes
# ---------------------------------------------------------------------------
DIMENSIONS: int = 64
WALK_LENGTH: int = 20
NUM_WALKS: int = 100
WINDOW: int = 5
MIN_COUNT: int = 1
WORKERS: int = 1


# ---------------------------------------------------------------------------
# Pipeline class
# ---------------------------------------------------------------------------

class GraphMLPipeline:
    """Train Node2Vec embeddings over the knowledge graph and serve recommendations.

    Parameters
    ----------
    graph_json_path:
        Path to the exported nodes/edges JSON (``graph_data.json``).
    cache_path:
        Where to persist the trained node embeddings.
    dimensions, walk_length, num_walks, window, min_count, workers:
        Node2Vec / Word2Vec hyperparameters. Defaults are tuned for a
        small (<1000 node) academic-paper knowledge graph on CPU.
    """

    def __init__(
        self,
        graph_json_path: Path = GRAPH_JSON_PATH,
        cache_path: Path = EMBEDDINGS_CACHE_PATH,
        dimensions: int = DIMENSIONS,
        walk_length: int = WALK_LENGTH,
        num_walks: int = NUM_WALKS,
        window: int = WINDOW,
        min_count: int = MIN_COUNT,
        workers: int = WORKERS,
    ) -> None:
        self.graph_json_path = graph_json_path
        self.cache_path = cache_path
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.window = window
        self.min_count = min_count
        self.workers = workers

        self._nodes: list[dict[str, Any]] = []
        self._edges: list[dict[str, Any]] = []
        self._node_by_id: dict[str, dict[str, Any]] = {}
        self._wv = None  # gensim KeyedVectors after training

        logger.info(
            "GraphMLPipeline init | graph_json=%s | dimensions=%d | "
            "walk_length=%d | num_walks=%d",
            self.graph_json_path, self.dimensions, self.walk_length, self.num_walks,
        )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_graph_json(self) -> dict[str, Any]:
        if not self.graph_json_path.exists():
            raise GraphMLError(
                f"Graph data not found at '{self.graph_json_path}'. "
                "Run relation_extractor.py (and knowledge_graph.py) first."
            )
        try:
            data = json.loads(self.graph_json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise GraphMLError(f"Cannot read '{self.graph_json_path}': {exc}") from exc

        self._nodes = data.get("nodes", [])
        self._edges = data.get("edges", [])
        self._node_by_id = {n["entity_id"]: n for n in self._nodes}

        if not self._nodes:
            raise GraphMLError(f"'{self.graph_json_path}' has no nodes — nothing to embed.")

        logger.info(
            "Loaded graph | nodes=%d | edges=%d", len(self._nodes), len(self._edges)
        )
        return data

    def _build_networkx_graph(self):
        try:
            import networkx as nx
        except ImportError as exc:
            raise GraphMLError(
                "networkx not installed. Run: pip install networkx"
            ) from exc

        G = nx.Graph()
        for n in self._nodes:
            G.add_node(n["entity_id"], entity_type=n["entity_type"], name=n["name"])

        for e in self._edges:
            src, tgt = e["source_id"], e["target_id"]
            # Skip edges that reference a node not present in this export
            # (can happen if graph_data.json was truncated / partially built)
            if src not in self._node_by_id or tgt not in self._node_by_id:
                continue
            weight = float(e.get("confidence", 1.0)) or 0.01
            G.add_edge(src, tgt, weight=weight, relation=e.get("relation", ""))

        logger.info(
            "Built networkx graph | nodes=%d | edges=%d",
            G.number_of_nodes(), G.number_of_edges(),
        )
        return G

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Load the graph, train Node2Vec, cache embeddings.

        Returns
        -------
        dict
            Summary stats: node_count, edge_count, train_seconds, dimensions.
        """
        logger.info("=" * 60)
        logger.info("Graph ML (Node2Vec) Pipeline — START")
        logger.info("=" * 60)

        self._load_graph_json()
        G = self._build_networkx_graph()

        if G.number_of_nodes() < 2:
            raise GraphMLError("Graph has fewer than 2 nodes — cannot train Node2Vec.")

        try:
            from node2vec import Node2Vec
        except ImportError as exc:
            raise GraphMLError(
                "node2vec not installed. Run: pip install node2vec"
            ) from exc

        t0 = time.time()
        logger.info("Generating biased random walks...")
        n2v = Node2Vec(
            G,
            dimensions=self.dimensions,
            walk_length=self.walk_length,
            num_walks=self.num_walks,
            workers=self.workers,
            weight_key="weight",
            quiet=True,
        )

        logger.info("Training Word2Vec on walks to learn node embeddings...")
        model = n2v.fit(window=self.window, min_count=self.min_count, batch_words=4)
        self._wv = model.wv
        train_seconds = time.time() - t0

        logger.info("Node2Vec training complete in %.2fs", train_seconds)

        self._save_cache()

        summary = {
            "node_count": G.number_of_nodes(),
            "edge_count": G.number_of_edges(),
            "dimensions": self.dimensions,
            "walk_length": self.walk_length,
            "num_walks": self.num_walks,
            "train_seconds": round(train_seconds, 2),
        }

        # Optional MLflow logging — never breaks the pipeline if unavailable.
        try:
            from src.components.experiment_tracker import mlflow_run
            with mlflow_run(
                run_name="graph_ml_node2vec",
                params={
                    "dimensions": self.dimensions,
                    "walk_length": self.walk_length,
                    "num_walks": self.num_walks,
                    "window": self.window,
                },
            ) as mlf:
                if mlf is not None:
                    mlf.log_metric("node_count", summary["node_count"])
                    mlf.log_metric("edge_count", summary["edge_count"])
                    mlf.log_metric("train_seconds", summary["train_seconds"])
        except Exception as exc:  # pragma: no cover - tracking is best-effort
            logger.warning("MLflow logging skipped: %s", exc)

        logger.info("=" * 60)
        logger.info("Graph ML (Node2Vec) Pipeline — DONE | %s", summary)
        logger.info("=" * 60)
        return summary

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vectors": {node_id: self._wv[node_id] for node_id in self._wv.index_to_key},
            "node_meta": self._node_by_id,
            "dimensions": self.dimensions,
        }
        try:
            with self.cache_path.open("wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            logger.info(
                "Saved %d node embeddings -> %s",
                len(payload["vectors"]), self.cache_path,
            )
        except Exception as exc:
            raise GraphMLError(f"Failed to save embeddings cache: {exc}") from exc

    # ------------------------------------------------------------------
    # Inference / recommendations
    # ------------------------------------------------------------------

    def get_related_papers(self, arxiv_id: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the top-k most similar PAPER nodes to the given arxiv_id.

        Loads the cached embeddings from disk if the model hasn't been
        trained in this process yet.

        Parameters
        ----------
        arxiv_id:
            Bare arXiv id, e.g. ``"2607.08757"`` (no version suffix).
        top_k:
            Number of related papers to return.

        Returns
        -------
        list[dict]
            Each item: {"arxiv_id", "title", "similarity"}.

        Raises
        ------
        GraphMLError
            If no cached/trained embeddings are available, or the paper
            isn't found in the graph.
        """
        if self._wv is None:
            self._load_cache_for_inference()

        target_entity_id = self._find_paper_entity_id(arxiv_id)
        if target_entity_id is None:
            raise GraphMLError(
                f"No PAPER node found in the knowledge graph for arxiv_id='{arxiv_id}'."
            )

        # Pull a generous number of neighbours, then filter down to PAPER type
        raw_neighbours = self._wv.most_similar(target_entity_id, topn=top_k * 10)

        related: list[dict[str, Any]] = []
        for entity_id, similarity in raw_neighbours:
            node = self._node_by_id.get(entity_id)
            if node is None or node["entity_type"] != "PAPER":
                continue
            node_arxiv_ids = node.get("source_arxiv_ids", [])
            related.append(
                {
                    "arxiv_id": node_arxiv_ids[0] if node_arxiv_ids else None,
                    "title": node["name"],
                    "similarity": round(float(similarity), 4),
                }
            )
            if len(related) >= top_k:
                break

        return related

    def _find_paper_entity_id(self, arxiv_id: str) -> str | None:
        for node in self._nodes:
            if node["entity_type"] == "PAPER" and arxiv_id in node.get("source_arxiv_ids", []):
                return node["entity_id"]
        return None

    def _load_cache_for_inference(self) -> None:
        if not self.cache_path.exists():
            raise GraphMLError(
                f"No cached embeddings at '{self.cache_path}'. "
                "Run `python -m src.components.graph_ml` to train first."
            )
        try:
            with self.cache_path.open("rb") as f:
                payload = pickle.load(f)
        except Exception as exc:
            raise GraphMLError(f"Failed to load embeddings cache: {exc}") from exc

        # Ensure nodes/edges metadata is loaded so entity lookups work even
        # if run() wasn't called first in this process.
        if not self._nodes:
            self._load_graph_json()

        # Wrap the cached dict in a tiny KeyedVectors-like shim so
        # get_related_papers() can call .most_similar() the same way
        # whether embeddings were just trained or loaded from disk.
        self._wv = _StaticVectors(payload["vectors"])


class _StaticVectors:
    """Minimal drop-in for gensim's KeyedVectors.most_similar(), backed by a
    plain dict of {node_id: numpy_vector} loaded from the pickle cache."""

    def __init__(self, vectors: dict[str, Any]) -> None:
        import numpy as np
        self._np = np
        self._vectors = {k: np.asarray(v) for k, v in vectors.items()}

    def __getitem__(self, key: str):
        return self._vectors[key]

    def most_similar(self, key: str, topn: int = 10) -> list[tuple[str, float]]:
        np = self._np
        target = self._vectors[key]
        target_norm = target / (np.linalg.norm(target) + 1e-10)

        scores: list[tuple[str, float]] = []
        for other_id, vec in self._vectors.items():
            if other_id == key:
                continue
            other_norm = vec / (np.linalg.norm(vec) + 1e-10)
            sim = float(np.dot(target_norm, other_norm))
            scores.append((other_id, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:topn]


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Graph ML (Node2Vec) pipeline")
    parser.add_argument(
        "--query", type=str, default=None,
        help="arXiv id to fetch related papers for (skips training if cache exists)",
    )
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    pipeline = GraphMLPipeline()

    if args.query:
        try:
            pipeline._load_cache_for_inference()
        except GraphMLError:
            print("No cache found — training Node2Vec first...")
            pipeline.run()
        results = pipeline.get_related_papers(args.query, top_k=args.top_k)
        print(f"\nPapers related to {args.query}:")
        for r in results:
            print(f"  - [{r['similarity']:.4f}] {r['title']} ({r['arxiv_id']})")
    else:
        summary = pipeline.run()
        print(f"\n[OK] Graph ML training complete: {summary}")