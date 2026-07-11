"""
airflow_dags/research_assistant_dag.py
-----------------------------------------
OPTIONAL: thin Airflow wrapper around src/pipeline/etl_pipeline.py.

Only add this (and install `apache-airflow`) if you actually want a
persistent Airflow webserver + scheduler running. For local development on
a resource-constrained laptop, `python -m src.pipeline.etl_pipeline` (run
manually or via cron — see the bottom of that file) does the same job
without the always-on daemon overhead.

This DAG intentionally contains NO pipeline logic itself — every task
calls into the real, tested components via `run_all()` / individual
`.run()` methods, so there's exactly one implementation to maintain.

Usage
-----
Drop this file into your Airflow DAGs folder (or point Airflow's
`dags_folder` at `airflow_dags/`), then:
    airflow dags trigger research_paper_pipeline
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "shubham",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "email_on_failure": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def _run_ingestion_through_relations(**kwargs):
    """Stages 1-6: arXiv fetch through relation extraction (no Neo4j needed)."""
    from src.pipeline.etl_pipeline import (
        DataIngestionPipeline, DataTransformationPipeline,
        EmbeddingGeneratorPipeline, VectorStorePipeline,
        NERExtractorPipeline, RelationExtractorPipeline,
    )
    DataIngestionPipeline().run()
    DataTransformationPipeline().run()
    EmbeddingGeneratorPipeline().run()
    VectorStorePipeline().run()
    NERExtractorPipeline().run()
    RelationExtractorPipeline().run()


def _run_knowledge_graph(**kwargs):
    """Stage 7: push extracted graph into Neo4j."""
    import json
    from src.components.knowledge_graph import Neo4jKGBuilder, GRAPH_JSON_PATH
    graph_data = json.loads(GRAPH_JSON_PATH.read_text(encoding="utf-8"))
    builder = Neo4jKGBuilder()
    builder.setup_indexes()
    builder.import_data(graph_data)
    builder.close()


def _run_graph_ml(**kwargs):
    """Stage 8: Node2Vec embeddings from the Neo4j export."""
    from src.components.graph_ml import GraphMLPipeline
    GraphMLPipeline().run()


def _run_topic_modeling(**kwargs):
    """Stage 9: BERTopic over cached chunk embeddings."""
    from src.components.topic_modeling import TopicModelingPipeline
    TopicModelingPipeline().run()


with DAG(
    "research_paper_pipeline",
    default_args=default_args,
    description="Daily arXiv ingestion -> GraphRAG + Graph ML + Topic Modeling",
    schedule_interval=timedelta(days=1),
    catchup=False,
) as dag:

    ingestion_through_relations = PythonOperator(
        task_id="ingestion_through_relation_extraction",
        python_callable=_run_ingestion_through_relations,
    )

    build_knowledge_graph = PythonOperator(
        task_id="build_neo4j_knowledge_graph",
        python_callable=_run_knowledge_graph,
    )

    graph_ml = PythonOperator(
        task_id="graph_ml_node2vec",
        python_callable=_run_graph_ml,
    )

    topic_modeling = PythonOperator(
        task_id="bertopic_topic_modeling",
        python_callable=_run_topic_modeling,
    )

    # Knowledge graph -> Graph ML is a hard dependency (Graph ML reads the
    # Neo4j export). Topic modeling only depends on the chunks/embeddings
    # from stage 1-6, so it can run in parallel with the KG branch.
    ingestion_through_relations >> build_knowledge_graph >> graph_ml
    ingestion_through_relations >> topic_modeling