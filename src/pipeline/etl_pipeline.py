"""
src/pipeline/etl_pipeline.py
------------------------------
Phase 5 — Orchestration: run the full ETL + Graph/Topic ML sequence as one
script.

Why a plain script instead of Airflow
---------------------------------------
Apache Airflow needs a webserver + scheduler + metadata DB running
continuously in the background — on a 16GB RAM laptop with no dedicated
GPU, that's a lot of always-on overhead for what is, at this project's
scale, a daily batch job over ~500 papers.

This module is the SAME orchestration logic Airflow would wrap — every
stage calls the existing component's ``.run()`` method, in the same
dependency order a DAG would enforce — just without a persistent daemon.
It can be:
  - run directly, on demand: ``python -m src.pipeline.etl_pipeline``
  - scheduled with a simple OS-level cron job (see bottom of this file)
  - wrapped by a single Airflow ``PythonOperator`` later if/when this
    project moves to a machine where running Airflow full-time makes sense
    (that wrapper is a 10-line file that just imports and calls
    ``run_all()`` below — no logic duplicated there).

Stage order (matches the dependency chain enforced here)
-----------------------------------------------------------
  1. DataIngestionPipeline        (arXiv API -> data/metadata.json)
  2. DataTransformationPipeline   (PDF -> cleaned, chunked text)
  3. EmbeddingGeneratorPipeline   (chunks -> dense vectors, cached)
  4. VectorStorePipeline          (vectors -> ChromaDB)
  5. NERExtractorPipeline         (chunks -> entities)
  6. RelationExtractorPipeline    (entities -> graph_data.json edges)
  7. Neo4jKGBuilder               (graph_data.json -> Neo4j)
  8. GraphMLPipeline              (Neo4j export -> Node2Vec embeddings)
  9. TopicModelingPipeline        (chunks + cached embeddings -> topics)

Each stage is wrapped so that a failure is logged with which stage failed,
and the exception re-raised — a partial pipeline failure should be loud,
not silently swallowed.

Usage
-----
    python -m src.pipeline.etl_pipeline                # run everything
    python -m src.pipeline.etl_pipeline --skip-neo4j   # skip stages 7-8
                                                        # (no Neo4j running)
"""

from __future__ import annotations

import argparse
import time
from typing import Callable

from src.logger import get_logger

logger = get_logger(__name__)


def _timed_stage(stage_name: str, fn: Callable[[], object]) -> object:
    """Run a single pipeline stage with consistent logging + timing."""
    logger.info("-" * 60)
    logger.info("STAGE START: %s", stage_name)
    logger.info("-" * 60)
    t0 = time.time()
    try:
        result = fn()
    except Exception:
        logger.error("STAGE FAILED: %s", stage_name, exc_info=True)
        raise
    logger.info("STAGE DONE: %s (%.2fs)", stage_name, time.time() - t0)
    return result


def run_all(skip_neo4j: bool = False) -> dict[str, object]:
    """Run the full pipeline end-to-end, stage by stage.

    Parameters
    ----------
    skip_neo4j:
        If True, skips knowledge-graph construction AND Graph ML (Node2Vec
        reads the Neo4j export, so it's skipped too) — useful for a quick
        local run when the Neo4j container isn't up. Topic modeling is
        independent of Neo4j and always runs.

    Returns
    -------
    dict
        One entry per stage with its return value / summary, for logging
        or for an Airflow XCom push if this is later wrapped in a DAG.
    """
    results: dict[str, object] = {}

    from src.components.data_ingestion import DataIngestionPipeline
    from src.components.data_transformation import DataTransformationPipeline
    from src.components.embedding_generator import EmbeddingGeneratorPipeline
    from src.components.vector_store import VectorStorePipeline
    from src.components.ner_extractor import NERExtractorPipeline
    from src.components.relation_extractor import RelationExtractorPipeline
    from src.components.topic_modeling import TopicModelingPipeline

    results["data_ingestion"] = _timed_stage(
        "Data Ingestion (arXiv API)", DataIngestionPipeline().run
    )
    results["data_transformation"] = _timed_stage(
        "Data Transformation (PDF -> chunks)", DataTransformationPipeline().run
    )
    results["embedding_generation"] = _timed_stage(
        "Embedding Generation", EmbeddingGeneratorPipeline().run
    )
    results["vector_store"] = _timed_stage(
        "Vector Store (ChromaDB)", VectorStorePipeline().run
    )
    results["ner_extraction"] = _timed_stage(
        "NER Extraction", NERExtractorPipeline().run
    )
    results["relation_extraction"] = _timed_stage(
        "Relation Extraction", RelationExtractorPipeline().run
    )

    if not skip_neo4j:
        from src.components.knowledge_graph import Neo4jKGBuilder, GRAPH_JSON_PATH
        import json

        def _build_kg():
            graph_data = json.loads(GRAPH_JSON_PATH.read_text(encoding="utf-8"))
            builder = Neo4jKGBuilder()
            builder.setup_indexes()
            builder.import_data(graph_data)
            builder.close()
            return {"status": "imported"}

        results["knowledge_graph"] = _timed_stage("Neo4j Knowledge Graph Build", _build_kg)

        from src.components.graph_ml import GraphMLPipeline

        results["graph_ml"] = _timed_stage(
            "Graph ML (Node2Vec)", GraphMLPipeline().run
        )
    else:
        logger.info("Skipping Neo4j + Graph ML stages (--skip-neo4j)")

    results["topic_modeling"] = _timed_stage(
        "Topic Modeling (BERTopic)", TopicModelingPipeline().run
    )

    logger.info("=" * 60)
    logger.info("FULL PIPELINE COMPLETE")
    logger.info("=" * 60)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full ETL + ML pipeline")
    parser.add_argument(
        "--skip-neo4j", action="store_true",
        help="Skip Neo4j knowledge-graph build and Graph ML stages",
    )
    args = parser.parse_args()

    summary = run_all(skip_neo4j=args.skip_neo4j)
    print("\n[OK] Pipeline finished. Stage summary:")
    for stage, result in summary.items():
        print(f"  - {stage}: {result}")


# ---------------------------------------------------------------------------
# Optional: schedule this daily WITHOUT running Airflow, via cron
# ---------------------------------------------------------------------------
# Add this line to `crontab -e` to run daily at 2 AM (adjust the path):
#
#   0 2 * * * cd /path/to/project && /path/to/venv/bin/python -m src.pipeline.etl_pipeline >> logs/cron.log 2>&1
#
# This gives the same "scheduled, retried-on-next-run, logged" behaviour
# Airflow would provide, without a persistent scheduler process.