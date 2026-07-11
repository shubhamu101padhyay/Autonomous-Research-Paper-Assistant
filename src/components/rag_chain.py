"""
src/components/rag_chain.py
-----------------------------
Phase 2 — RAG Chain: Retrieval-Augmented Generation over the paper corpus.

Architecture
------------
                  user query (str)
                       │
                 ┌─────▼──────┐
                 │  Embedder  │  (same all-MiniLM-L6-v2 used at ingest time)
                 └─────┬──────┘
                       │  384-dim query vector
                 ┌─────▼──────┐
                 │  ChromaDB  │  cosine ANN search → top-k chunks + metadata
                 └─────┬──────┘
                       │  retrieved docs
       ┌───────────────▼───────────────────────────────┐
       │  Context builder  (chunk texts + citations)    │
       └───────────────┬───────────────────────────────┘
                       │  formatted prompt
                 ┌─────▼──────┐
                 │    LLM     │  configurable via env vars (see _get_llm)
                 └─────┬──────┘
                       │  raw answer text
                 ┌─────▼──────────────────┐
                 │  RAGResponse dataclass  │  answer + deduplicated citations
                 └────────────────────────┘

LLM Selection Priority (auto-detected from env vars)
------------------------------------------------------
  1. OPENAI_API_KEY  → ChatOpenAI (gpt-4o-mini by default)
  2. ANTHROPIC_API_KEY → ChatAnthropic (claude-3-haiku)
  3. GOOGLE_API_KEY   → ChatGoogleGenerativeAI (gemini-1.5-flash)
  4. (no key set)     → Local HuggingFace pipeline (google/flan-t5-base, CPU)

Override the LLM by passing a pre-built LangChain chat model to RAGChain().

Usage
-----
    from src.components.rag_chain import RAGChain
    chain = RAGChain()
    response = chain.query("What is the role of self-attention in transformers?")
    print(response.answer)
    for c in response.citations:
        print(c)
"""

from __future__ import annotations

import json
import os
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.exception import RAGChainError
from src.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CHROMA_DB_DIR: Path = PROJECT_ROOT / "artifacts" / "chroma_db"
EMBEDDINGS_CACHE: Path = PROJECT_ROOT / "artifacts" / "embeddings" / "embeddings_cache.pkl"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
COLLECTION_NAME: str = "research_papers"
EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K: int = 5

# Prompt template — {context} and {question} are filled at call time
PROMPT_TEMPLATE: str = textwrap.dedent("""\
    You are an expert AI research assistant specializing in machine learning and NLP.
    Use ONLY the following retrieved excerpts from research papers to answer the question.
    If the answer cannot be found in the excerpts, say "I don't have enough information \
in the retrieved papers to answer this question."

    Be concise, accurate, and cite the paper titles where relevant.

    --- Retrieved Excerpts ---
    {context}
    --- End of Excerpts ---

    Question: {question}

    Answer:""")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Citation:
    """Structured reference to a source paper chunk."""
    arxiv_id: str
    title: str
    authors: list[str]
    primary_category: str
    published: str
    abs_url: str
    chunk_index: int
    relevance_score: float      # 1 - cosine_distance (higher = more relevant)

    def __str__(self) -> str:
        author_str = ", ".join(self.authors[:3])
        if len(self.authors) > 3:
            author_str += " et al."
        return (
            f"[arXiv:{self.arxiv_id}] {self.title}\n"
            f"  Authors : {author_str}\n"
            f"  Category: {self.primary_category} | Published: {self.published[:10]}\n"
            f"  URL     : {self.abs_url}\n"
            f"  Relevance: {self.relevance_score:.4f} (chunk {self.chunk_index})"
        )


@dataclass
class RAGResponse:
    """Complete structured response from the RAG chain."""
    query: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    num_chunks_retrieved: int = 0
    llm_provider: str = "unknown"

    def format(self) -> str:
        """Return a pretty-printed string of the full response."""
        lines = [
            "=" * 70,
            f"QUERY: {self.query}",
            "=" * 70,
            "",
            "ANSWER:",
            "-" * 70,
            self.answer.strip(),
            "",
            f"SOURCES ({len(self.citations)} unique papers retrieved):",
            "-" * 70,
        ]
        for i, c in enumerate(self.citations, 1):
            lines.append(f"\n[{i}] {c}")
        lines.append("")
        lines.append(f"[LLM: {self.llm_provider} | chunks retrieved: {self.num_chunks_retrieved}]")
        lines.append("=" * 70)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _get_llm(override_llm: Any = None) -> tuple[Any, str]:
    """Select and initialise the best available LLM.

    Returns
    -------
    tuple[LangChain chat model, provider name string]
    """
    if override_llm is not None:
        return override_llm, "custom"

    # 1. OpenAI
    if os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI
            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            llm = ChatOpenAI(model=model_name, temperature=0.1)
            logger.info("LLM: ChatOpenAI | model=%s", model_name)
            return llm, f"OpenAI/{model_name}"
        except ImportError:
            logger.warning("langchain-openai not installed, trying next provider.")

    # 2. Anthropic
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            from langchain_anthropic import ChatAnthropic
            model_name = os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")
            llm = ChatAnthropic(model=model_name, temperature=0.1)
            logger.info("LLM: ChatAnthropic | model=%s", model_name)
            return llm, f"Anthropic/{model_name}"
        except ImportError:
            logger.warning("langchain-anthropic not installed, trying next provider.")

    # 3. Google Gemini
    if os.getenv("GOOGLE_API_KEY"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            model_name = os.getenv("GOOGLE_MODEL", "gemini-1.5-flash")
            llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.1)
            logger.info("LLM: ChatGoogleGenerativeAI | model=%s", model_name)
            return llm, f"Google/{model_name}"
        except ImportError:
            logger.warning("langchain-google-genai not installed, trying local fallback.")

    # 4. Local HuggingFace seq2seq model (CPU, no API key needed)
    logger.warning(
        "No API key found (OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY). "
        "Falling back to local HuggingFace model (google/flan-t5-base). "
        "Answers will be limited — set an API key for best quality."
    )
    model_name = os.getenv("LOCAL_HF_MODEL", "google/flan-t5-base")
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        from langchain_core.language_models.llms import LLM
        from langchain_core.callbacks.manager import CallbackManagerForLLMRun
        from typing import Optional

        logger.info("Loading local HuggingFace model: %s ...", model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        hf_model  = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        logger.info("LLM: local seq2seq | model=%s", model_name)

        # Wrap in a LangChain-compatible LLM class
        class _LocalSeq2SeqLLM(LLM):
            _tokenizer: Any = None
            _model: Any = None
            _max_new_tokens: int = 512

            class Config:
                arbitrary_types_allowed = True

            @property
            def _llm_type(self) -> str:
                return "local_seq2seq"

            def _call(
                self,
                prompt: str,
                stop: Optional[list[str]] = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any,
            ) -> str:
                import torch
                inputs = self._tokenizer(
                    prompt, return_tensors="pt",
                    max_length=1024, truncation=True,
                )
                with torch.no_grad():
                    outputs = self._model.generate(
                        **inputs,
                        max_new_tokens=self._max_new_tokens,
                        do_sample=False,
                    )
                return self._tokenizer.decode(outputs[0], skip_special_tokens=True)

        llm_instance = _LocalSeq2SeqLLM()
        llm_instance._tokenizer = tokenizer
        llm_instance._model = hf_model
        return llm_instance, f"HuggingFace/{model_name}"

    except Exception as exc:
        raise RAGChainError(
            f"No LLM available. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or "
            f"GOOGLE_API_KEY, or ensure transformers is installed. Error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Embedding function wrapper (uses same model as ingest)
# ---------------------------------------------------------------------------

class _SentenceTransformerEmbeddings:
    """Thin wrapper making our ST model compatible with LangChain/ChromaDB interfaces."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name, device="cpu")
            logger.info("Embedding model '%s' loaded for retrieval.", model_name)
        except Exception as exc:
            raise RAGChainError(
                f"Cannot load embedding model '{model_name}': {exc}"
            ) from exc

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string (used by retrievers)."""
        vec = self._model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents (required by LangChain interface)."""
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vecs.tolist()

    # LangChain ChromaDB integration calls this
    def __call__(self, input: list[str]) -> list[list[float]]:
        return self.embed_documents(input)


# ---------------------------------------------------------------------------
# Main RAG chain class
# ---------------------------------------------------------------------------

class RAGChain:
    """End-to-end Retrieval-Augmented Generation chain.

    Parameters
    ----------
    top_k:
        Number of chunks to retrieve per query.
    llm:
        Pre-built LangChain chat model. If None, auto-selected from env vars.
    chroma_dir:
        Path to the persistent ChromaDB directory.
    collection_name:
        Name of the ChromaDB collection to query.
    embedding_model:
        SentenceTransformer model identifier (must match ingest-time model).
    """

    def __init__(
        self,
        top_k: int = DEFAULT_TOP_K,
        llm: Any = None,
        chroma_dir: Path = CHROMA_DB_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ) -> None:
        self.top_k = top_k
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name

        logger.info(
            "RAGChain init | top_k=%d | collection=%s | chroma_dir=%s",
            top_k, collection_name, chroma_dir,
        )

        # Embedding model (shared between retrieval and query encoding)
        self._embedder = _SentenceTransformerEmbeddings(embedding_model)

        # ChromaDB collection
        self._collection = self._init_collection()

        # LLM
        self._llm, self._llm_provider = _get_llm(llm)

        logger.info("RAGChain ready | llm_provider=%s", self._llm_provider)

    # ------------------------------------------------------------------

    def _init_collection(self):
        """Connect to the existing ChromaDB collection."""
        try:
            import chromadb
        except ImportError as exc:
            raise RAGChainError("chromadb not installed.") from exc

        if not self.chroma_dir.exists():
            raise RAGChainError(
                f"ChromaDB directory not found: '{self.chroma_dir}'. "
                "Run VectorStorePipeline first."
            )

        try:
            client = chromadb.PersistentClient(path=str(self.chroma_dir))
            collection = client.get_collection(self.collection_name)
            doc_count = collection.count()
        except Exception as exc:
            raise RAGChainError(
                f"Cannot open ChromaDB collection '{self.collection_name}': {exc}"
            ) from exc

        logger.info(
            "Connected to ChromaDB | collection=%s | documents=%d",
            self.collection_name, doc_count,
        )
        return collection

    # ------------------------------------------------------------------

    def _retrieve(self, query: str) -> tuple[list[str], list[dict], list[float]]:
        """Embed the query and perform ANN search in ChromaDB.

        Returns
        -------
        tuple of (documents, metadatas, distances)
        """
        try:
            q_vec = self._embedder.embed_query(query)
            results = self._collection.query(
                query_embeddings=[q_vec],
                n_results=min(self.top_k, self._collection.count()),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RAGChainError(f"ChromaDB retrieval failed: {exc}") from exc

        docs      = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        logger.info(
            "Retrieved %d chunks | distances: [%s]",
            len(docs),
            ", ".join(f"{d:.4f}" for d in distances),
        )
        return docs, metadatas, distances

    # ------------------------------------------------------------------

    def _build_context(self, docs: list[str], metadatas: list[dict]) -> str:
        """Concatenate retrieved chunks into a numbered context block."""
        parts = []
        for i, (doc, meta) in enumerate(zip(docs, metadatas), 1):
            title = meta.get("title", "Unknown")
            arxiv_id = meta.get("arxiv_id", "?")
            chunk_idx = meta.get("chunk_index", 0)
            parts.append(
                f"[Excerpt {i} | arXiv:{arxiv_id} | chunk {chunk_idx}]\n"
                f"Title: {title}\n"
                f"{doc.strip()}"
            )
        return "\n\n".join(parts)

    # ------------------------------------------------------------------

    def _build_citations(
        self, metadatas: list[dict], distances: list[float]
    ) -> list[Citation]:
        """Build deduplicated Citation objects ordered by relevance.

        Multiple chunks from the same paper collapse into a single citation
        using the most relevant (lowest distance) chunk's metadata.
        """
        # arxiv_id → (best_distance, metadata, chunk_index)
        best: dict[str, tuple[float, dict, int]] = {}

        for meta, dist in zip(metadatas, distances):
            aid = meta.get("arxiv_id", "unknown")
            if aid not in best or dist < best[aid][0]:
                best[aid] = (dist, meta, meta.get("chunk_index", 0))

        citations: list[Citation] = []
        for aid, (dist, meta, chunk_idx) in best.items():
            # Deserialise JSON-encoded list fields
            authors_raw = meta.get("authors", "[]")
            if isinstance(authors_raw, str):
                try:
                    authors = json.loads(authors_raw)
                except json.JSONDecodeError:
                    authors = [authors_raw]
            else:
                authors = authors_raw

            citations.append(
                Citation(
                    arxiv_id=aid,
                    title=meta.get("title", "Unknown"),
                    authors=authors,
                    primary_category=meta.get("primary_category", ""),
                    published=meta.get("published", ""),
                    abs_url=meta.get("abs_url", ""),
                    chunk_index=chunk_idx,
                    relevance_score=round(1.0 - dist, 4),
                )
            )

        # Sort by relevance descending
        citations.sort(key=lambda c: c.relevance_score, reverse=True)
        return citations

    # ------------------------------------------------------------------

    def _generate(self, context: str, question: str) -> str:
        """Fill the prompt template and call the LLM."""
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)

        try:
            # LangChain v0.2+ unified interface: both chat models and LLMs
            # respond to .invoke() with a string or AIMessage
            from langchain_core.messages import HumanMessage

            if hasattr(self._llm, "invoke"):
                # Try chat model interface first
                try:
                    response = self._llm.invoke(prompt)
                    if hasattr(response, "content"):
                        return response.content.strip()
                    return str(response).strip()
                except Exception:
                    # Some LLMs don't accept plain strings — wrap in HumanMessage
                    response = self._llm.invoke([HumanMessage(content=prompt)])
                    if hasattr(response, "content"):
                        return response.content.strip()
                    return str(response).strip()
            else:
                # Legacy LLM interface
                return self._llm(prompt).strip()

        except Exception as exc:
            raise RAGChainError(f"LLM generation failed: {exc}") from exc

    # ------------------------------------------------------------------

    def query(self, question: str) -> RAGResponse:
        """Run the full RAG pipeline for a single question.

        Parameters
        ----------
        question:
            Natural-language question about the paper corpus.

        Returns
        -------
        RAGResponse
            Structured object containing the answer and source citations.

        Raises
        ------
        RAGChainError
            On retrieval or generation failure.
        """
        logger.info("RAG query: '%s'", question[:80])

        # Step 1: Retrieve
        docs, metadatas, distances = self._retrieve(question)

        if not docs:
            logger.warning("No chunks retrieved for query.")
            return RAGResponse(
                query=question,
                answer="No relevant documents were found in the knowledge base for this query.",
                citations=[],
                num_chunks_retrieved=0,
                llm_provider=self._llm_provider,
            )

        # Step 2: Build context
        context = self._build_context(docs, metadatas)
        logger.debug("Context length: %d chars", len(context))

        # Step 3: Generate answer
        answer = self._generate(context, question)
        logger.info("Answer generated (%d chars)", len(answer))

        # Step 4: Build citations
        citations = self._build_citations(metadatas, distances)

        return RAGResponse(
            query=question,
            answer=answer,
            citations=citations,
            num_chunks_retrieved=len(docs),
            llm_provider=self._llm_provider,
        )
