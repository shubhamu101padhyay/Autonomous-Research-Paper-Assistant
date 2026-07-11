# Advanced ML Proof of Concepts (PoC)

This directory contains experimental code and Proof of Concept (PoC) scripts for advanced Machine Learning and data orchestration workflows intended for the Autonomous Research Paper Assistant.

## Purpose

The main application stack (FastAPI, Docker, standard RAG) is designed to be lightweight and deployable without heavy computational requirements. The scripts in this directory represent advanced features that were planned but are not currently implemented in the core production codebase due to hardware constraints, scope limitations, and the desire to keep the core app streamlined.

These scripts are designed for future integration and are better suited for cloud environments or local setups with dedicated GPU resources.

## Contents

1. **`01_airflow_orchestration.py`**: A basic Apache Airflow DAG demonstrating how we would orchestrate the end-to-end data pipeline (extracting from arXiv, chunking, updating the Neo4j Knowledge Graph, and updating ChromaDB).
2. **`02_bertopic_modeling.py`**: A script illustrating the use of the `bertopic` library to extract latent topics from research paper abstracts, enabling deeper literature clustering and discovery.
3. **`03_graph_ml_node2vec.py`**: A graph machine learning demonstration using `networkx` and `node2vec` to generate node embeddings from our Knowledge Graph data. This sets the foundation for advanced link prediction or paper recommendation systems.

## Usage

These files are currently standalone scripts. They are **not** executed by the main FastAPI application. To run them locally, ensure you have the necessary dependencies installed (e.g., `apache-airflow`, `bertopic`, `networkx`, `node2vec`), which may not be present in the main project `requirements.txt` to keep the production image size small.
