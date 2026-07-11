Project Context: Autonomous Research Paper Assistant
(Full context for continuing this project in a new AI chat — paste this entire document as your first message)
👋 Instructions for the AI reading this
I'm building an end-to-end ML/DL project. Below is the complete project brief, architecture, and my current progress. Please read through everything, understand the full scope, and then help me continue from the "Current Status / Next Step" section at the bottom. Don't repeat the architecture back to me unless I ask — just pick up where I left off.
🎯 PROJECT GOAL
Build a RAG-based (Retrieval Augmented Generation) system that reads research papers, answers questions about them with source citations, summarizes them, and builds a Knowledge Graph showing relationships between papers.

🧩 PROBLEM STATEMENT
Researchers/students have thousands of papers and can't read them all manually. This system retrieves answers to specific questions from a paper database (with source citations) and visualizes a network of related papers.

🛠️ TECHNIQUES & SKILLS INVOLVED
RAG Pipeline — LLM + Vector DB for retrieval + generation
NER (Named Entity Recognition) — extract entities (authors, methods, datasets, concepts) from papers
Relation Extraction — identify relationships between entities
Knowledge Graph Construction — Neo4j graph of papers/concepts/authors
Graph ML (Node2Vec/GNN) — related paper recommendations, trend prediction
Unsupervised ML (Topic Modeling) — BERTopic/LDA for clustering papers
Embeddings — Sentence-Transformers for chunk vectorization
🏗️ THIS IS A FULL END-TO-END PROJECT (not just a notebook)
I already know CI/CD and ETL concepts, so this must include:
ETL Pipeline:

Extract: Fetch papers live from the arXiv API (not a static bulk download)
Transform: PDF parsing, cleaning, chunking, embedding generation
Load: Push into Vector DB (ChromaDB) + Knowledge Graph (Neo4j)
Orchestration: Apache Airflow or Prefect
CI/CD Pipeline:

GitHub Actions for automated testing
Docker containerization (backend + frontend + Neo4j)
MLflow for model/embedding version tracking (I already have MLflow experience)
Automated deployment (Render/Railway/AWS)
💻 TECH STACK
LayerToolLLM/RAGLangChain or LlamaIndexVector DBChromaDB / FAISSKnowledge GraphNeo4jEmbeddingsSentence-TransformersTopic ModelingBERTopicBackendFastAPIFrontendStreamlitPDF ParsingPyMuPDF / GROBIDOrchestrationAirflow / PrefectCI/CDGitHub Actions + DockerTrackingMLflow📊 DATASET APPROACH
Dataset source is the arXiv API — live fetch, not a static bulk download (this itself is the "Extract" step of the ETL pipeline). Plan is to fetch a subset of ~500–1000 papers from categories like cs.LG / cs.CL to keep processing time reasonable.
Sample record structure:

{
  "id": "2101.00001",
  "title": "Attention Is All You Need",
  "abstract": "The dominant sequence transduction models...",
  "authors": "Vaswani, A. et al.",
  "categories": "cs.LG cs.CL",
  "pdf_url": "https://arxiv.org/pdf/2101.00001"
}
⚠️ IMPORTANT — dataset size constraint: I do NOT want the full Kaggle arXiv dataset (the full metadata file is ~5.8 GB — 1.7M+ papers). My laptop can't handle that and it'll make everything slow to process/train. Please make sure any ingestion code:

Filters to only 1-2 categories (e.g. cs.LG, cs.CL) at fetch time, not after downloading everything
Limits to ~500-1000 papers max
Uses the live arXiv API (http://export.arxiv.org/api/query) with category + date-range query params to pull only a small, targeted subset directly — this is cleaner than downloading the full Kaggle dump and filtering locally
If the Kaggle dataset is used at all (e.g. for quick metadata exploration), only load it in chunks / with a row limit — never load the full file into memory
📁 COMPLETE FOLDER STRUCTURE (already finalized)
Research-Paper-Assistant/
│
├── artifacts/                          # Saved outputs (embeddings, models, processed data)
│   ├── raw_papers/                     # Fetched PDFs/metadata from arXiv
│   ├── processed_chunks/               # Cleaned + chunked text
│   ├── embeddings/                     # Cached embedding vectors
│   └── kg_exports/                     # Knowledge graph snapshots
│
├── data/
│   ├── raw/                            # Temporary landing zone (ETL Extract stage)
│   └── metadata.json                   # arXiv paper metadata cache
│
├── src/
│   ├── __init__.py
│   ├── components/                     # Core logic, one file per responsibility
│   │   ├── __init__.py
│   │   ├── data_ingestion.py           # arXiv API fetch logic
│   │   ├── data_transformation.py      # PDF parsing, cleaning, chunking
│   │   ├── embedding_generator.py      # Sentence-Transformers embedding logic
│   │   ├── vector_store.py             # ChromaDB load/query wrapper
│   │   ├── ner_extractor.py            # NER + entity extraction
│   │   ├── relation_extractor.py       # Relation extraction between entities
│   │   ├── knowledge_graph.py          # Neo4j graph construction + queries
│   │   ├── graph_ml.py                 # Node2Vec/GNN recommendations
│   │   ├── topic_modeling.py           # BERTopic clustering
│   │   └── rag_chain.py                # LangChain/LlamaIndex RAG pipeline
│   │
│   ├── pipeline/                       # Orchestrated end-to-end flows
│   │   ├── __init__.py
│   │   ├── etl_pipeline.py             # Extract → Transform → Load, called by Airflow
│   │   ├── training_pipeline.py        # Embedding/model (re)generation pipeline
│   │   └── inference_pipeline.py       # Query → retrieve → generate → cite
│   │
│   ├── logger.py                       # Centralized logging config
│   ├── exception.py                    # Custom exception handling
│   ├── utils.py                        # Common helper functions
│   └── config.py                       # Config loader (paths, API keys, constants)
│
├── config/
│   └── config.yaml                     # Central config (chunk size, model names, DB URIs, arXiv categories)
│
├── mlruns/                             # MLflow tracking store (auto-generated)
│
├── api/
│   ├── __init__.py
│   ├── main.py                         # FastAPI app entrypoint
│   ├── routes/
│   │   ├── query_routes.py             # /ask, /search endpoints
│   │   └── graph_routes.py             # /related-papers, /graph-viz endpoints
│   └── schemas.py                      # Pydantic request/response models
│
├── streamlit_app/
│   └── app.py                          # Streamlit dashboard (Q&A + graph viz)
│
├── airflow_dags/
│   └── paper_etl_dag.py                # DAG: fetch → parse → embed → load (scheduled)
│
├── tests/
│   ├── test_data_ingestion.py
│   ├── test_rag_chain.py
│   ├── test_api.py
│   └── test_knowledge_graph.py
│
├── .github/
│   └── workflows/
│       ├── ci.yml                      # Run tests on every push/PR
│       └── cd.yml                      # Build Docker + deploy on merge to main
│
├── notebooks/                          # Exploratory work only, not production code
│   └── exploration.ipynb
│
├── Dockerfile                          # Backend + frontend image
├── docker-compose.yml                  # FastAPI + Streamlit + Neo4j + Chroma services
├── requirements.txt
├── setup.py                            # Makes src/ pip-installable (optional but clean)
├── .env.example                        # Template for API keys, DB URIs
├── .gitignore
└── README.md
Rationale behind structure (for context, already agreed on)
src/components/ = atomic building blocks (one job each). src/pipeline/ = wires components together into a runnable flow. Airflow DAGs call pipeline/etl_pipeline.py, not individual components directly — keeps orchestration decoupled from logic.
config/config.yaml + config.py centralizes all tunable values (chunk size, embedding model name, Neo4j URI).
api/ is kept separate from streamlit_app/ — FastAPI backend is independent so other frontends could be added later.
tests/ is CI/CD-ready structure for GitHub Actions.
mlruns/ and artifacts/ are gitignored — generated data, not committed.
🗺️ DEVELOPMENT ROADMAP (8 phases)
Phase 1: ETL pipeline (fetch → parse → chunk → embed)
Phase 2: Vector DB + basic RAG pipeline
Phase 3: NER + Knowledge Graph construction
Phase 4: Graph ML — recommendations
Phase 5: FastAPI backend + Streamlit frontend
Phase 6: Dockerize everything
Phase 7: CI/CD setup (GitHub Actions)
Phase 8: Deployment (Railway/Render/AWS)
🔄 HOW I WANT TO WORK
Build phase-wise, one at a time, don't jump ahead
I prefer understanding the rationale behind structural/design decisions, not just receiving code
I'm already comfortable with MLflow, CI/CD, and ETL concepts generally — no need to over-explain those fundamentals, focus on how they apply here
📍 CURRENT STATUS / NEXT STEP
Folder architecture is finalized (above). We are about to start Phase 1: ETL Pipeline.
Open decision I still need to make: Should Phase 1 start with a plain Python ETL script first (fetch → parse → chunk → embed, tested standalone) and then get wrapped into an Airflow DAG afterward — or should we set up the Airflow DAG directly from the start?
Please help me decide this first, then start writing Phase 1 code (starting with src/components/data_ingestion.py — the arXiv API fetch logic), following the logger.py / exception.py / utils.py pattern shown in the folder structure above.