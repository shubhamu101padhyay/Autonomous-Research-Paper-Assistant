# Autonomous Research Paper Assistant 🧠📄

![Python](https://img.shields.io/badge/python-3.10-blue.svg)
![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Docker](https://img.shields.io/badge/Docker-Enabled-blueviolet.svg)

## Overview
The **Autonomous Research Paper Assistant** is an advanced GraphRAG-powered AI application designed to help researchers parse, understand, and synthesize machine learning research papers. 

By leveraging a dual-database Retrieval-Augmented Generation (RAG) architecture, the assistant retrieves specific textual excerpts while simultaneously traversing a knowledge graph of authors, methods, datasets, and concepts. This ensures highly contextualized and accurate answers to complex research queries.

## Architecture
The system is built on a robust, autonomous pipeline consisting of several key phases:

1. **Data Ingestion:** Fetches real-time research paper metadata from the arXiv API.
2. **Data Transformation:** Downloads PDFs, extracts raw text, cleans it, and intelligently chunks it using LangChain.
3. **Vector & Graph Storage:**
   - **ChromaDB:** Stores dense vector embeddings of text chunks for semantic similarity search.
   - **Neo4j:** Stores extracted Named Entities (NER) and their relationships to map out a structural Knowledge Graph.
4. **GraphRAG Synthesis:** Combines semantic vector retrieval with graph neighbor traversals. The combined context is passed to an LLM to generate the final synthesized response.

*(Note: Out-of-the-box, the system uses a local, lightweight fallback LLM (`google/flan-t5-base`) for synthesis to ensure it runs anywhere. For production-grade answers, simply provide an OpenAI, Anthropic, or Google API key to instantly swap in a powerful reasoning model).*

## Tech Stack
| Component | Technology |
|---|---|
| **Backend Framework** | FastAPI |
| **Frontend UI** | Streamlit |
| **Vector Database** | ChromaDB |
| **Graph Database** | Neo4j |
| **Orchestration** | Docker & Docker Compose |
| **NLP & Pipelines** | LangChain, spaCy, Transformers |
| **CI/CD** | GitHub Actions |

---

## Repository Structure
```text
├── api/                   # FastAPI backend services
├── streamlit_app/         # Streamlit frontend UI
├── advanced_ml/           # Advanced ML & Orchestration Proof of Concepts
├── docker-compose.yml     # Docker orchestration
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

## Advanced Machine Learning & Orchestration (Proof of Concepts)

The `advanced_ml/` folder contains standard production-grade blueprints for:

- **Apache Airflow:** Automating the data engineering pipeline (arXiv -> Chunks -> Vector/Graph DBs).
- **BERTopic Modeling:** Deep semantic clustering to discover latent research topics from abstracts.
- **Node2Vec Graph ML:** Generating dense node embeddings from the Neo4j topology for downstream ML tasks.

These experimental modules are explicitly decoupled from the main lightweight FastAPI/Streamlit stack to isolate heavy GPU/compute workloads and keep the runtime efficient.

---

## Setup & Installation

### Method 1: Docker Compose (Recommended)
The easiest way to run the entire stack (Frontend, Backend, and Neo4j Database) is via Docker.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/autonomous-research-assistant.git
   cd autonomous-research-assistant
   ```
2. **Spin up the containers:**
   ```bash
   docker-compose up --build -d
   ```
3. **Access the services:**
   - **Streamlit Web UI:** [http://localhost:8501](http://localhost:8501)
   - **FastAPI Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
   - **Neo4j Browser:** [http://localhost:7474](http://localhost:7474)

### Method 2: Local Python Environment
If you prefer to run the application locally without Docker, you will need a running Neo4j instance.

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```
3. **Set Environment Variables:**
   Create a `.env` file in the root directory and add your credentials:
   ```env
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=your_password
   OPENAI_API_KEY=your_api_key_here  # Optional
   ```
4. **Start the FastAPI Backend:**
   ```bash
   python -m uvicorn api.main:app --reload
   ```
5. **Start the Streamlit Frontend (in a new terminal):**
   ```bash
   python -m streamlit run streamlit_app/app.py
   ```

---

## Credits
Developed by **Shubham Upadhyay**
