"""
src/components/ner_extractor.py
--------------------------------
Phase 3 Step 1 — Named Entity Recognition over research paper chunks.

Entity Types Extracted
----------------------
  PAPER      — the paper itself (from metadata, reliable ground truth)
  AUTHOR     — paper author(s) (from metadata + spaCy PERSON fallback)
  METHOD     — algorithms, architectures, techniques (rule-based + spaCy)
  DATASET    — benchmark datasets (rule-based + spaCy ORG/PRODUCT)
  CONCEPT    — key ML/NLP ideas and terminology (rule-based + KeyBERT-style)
  INSTITUTION— universities, labs, companies (spaCy ORG)

Strategy — Three-layer Hybrid
-------------------------------
Layer 1 — Metadata extraction (exact, zero noise):
    Paper titles, arXiv IDs, and author lists come directly from the
    curated metadata in chunked_data.json, bypassing any NLP uncertainty.

Layer 2 — Rule-based entity ruler (deterministic):
    spaCy EntityRuler with hand-curated patterns for ML/NLP terminology
    (e.g., "BERT", "LoRA", "ImageNet", "transformer", "attention").
    These patterns are matched before the statistical model, guaranteeing
    they are tagged even if the statistical model misses them.

Layer 3 — spaCy statistical NER (en_core_web_sm):
    Catches PERSON, ORG, and PRODUCT entities not covered by rules.
    Used as a fallback; label-mapped to our schema.

Output
------
List of ``EntityRecord`` objects (one per unique entity per paper), ready
to be consumed by ``RelationExtractorPipeline``.

Usage
-----
    python -m src.components.ner_extractor          # test on first 3 papers
    python -m src.components.ner_extractor --all    # all papers
"""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.exception import NERExtractionError
from src.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CHUNKS_JSON: Path = PROJECT_ROOT / "artifacts" / "processed_chunks" / "chunked_data.json"
KG_EXPORTS_DIR: Path = PROJECT_ROOT / "artifacts" / "kg_exports"

# ---------------------------------------------------------------------------
# Entity type constants
# ---------------------------------------------------------------------------
PAPER       = "PAPER"
AUTHOR      = "AUTHOR"
METHOD      = "METHOD"
DATASET     = "DATASET"
CONCEPT     = "CONCEPT"
INSTITUTION = "INSTITUTION"

# ---------------------------------------------------------------------------
# Known ML/NLP entity patterns (seed dictionary — deterministic matching)
# ---------------------------------------------------------------------------

# fmt: off
KNOWN_METHODS: list[str] = [
    # Core architectures
    "Transformer", "BERT", "GPT", "GPT-2", "GPT-3", "GPT-4", "LLaMA",
    "LLaMA-2", "Llama", "Mistral", "Gemma", "T5", "FLAN-T5", "flan-t5",
    "RoBERTa", "DeBERTa", "ALBERT", "XLNet", "ELECTRA", "DistilBERT",
    "CLIP", "DALL-E", "Stable Diffusion", "Diffusion", "DDPM", "DDIM",
    "VAE", "GAN", "VQ-VAE", "VQ-GAN", "ViT", "Swin", "ResNet", "EfficientNet",
    "MobileNet", "YOLO", "Mamba", "Mamba2", "SSM", "S4",
    # Techniques
    "LoRA", "QLoRA", "PEFT", "Adapter", "Prompt Tuning", "Prefix Tuning",
    "RLHF", "DPO", "PPO", "SFT", "fine-tuning", "pre-training",
    "self-attention", "cross-attention", "multi-head attention",
    "attention mechanism", "positional encoding", "layer normalization",
    "batch normalization", "dropout", "weight decay", "gradient clipping",
    "knowledge distillation", "quantization", "pruning", "sparsification",
    "retrieval augmented generation", "RAG", "chain-of-thought", "CoT",
    "in-context learning", "few-shot learning", "zero-shot learning",
    "contrastive learning", "self-supervised learning", "transfer learning",
    "meta-learning", "federated learning", "continual learning",
    "Node2Vec", "GNN", "GCN", "GraphSAGE", "GAT", "graph neural network",
    "HNSW", "ANN", "vector search", "embeddings",
    "BERTopic", "LDA", "topic modeling", "NER", "POS tagging",
    "named entity recognition", "relation extraction",
    # Specific from our corpus
    "Low-Rank Regularization", "SLORR", "Selective Training",
    "Euler-Maruyama", "score matching", "diffusion sampling",
    "Latent Memory Palace", "autoregressive", "next-token prediction",
]

KNOWN_DATASETS: list[str] = [
    "ImageNet", "CIFAR-10", "CIFAR-100", "MNIST", "COCO", "Pascal VOC",
    "SQuAD", "GLUE", "SuperGLUE", "MMLU", "BIG-Bench", "HellaSwag",
    "ARC", "TruthfulQA", "GSM8K", "HumanEval", "MBPP",
    "CommonCrawl", "The Pile", "C4", "Wikipedia",
    "OpenImages", "LAION", "WIT", "Conceptual Captions",
    "LibriSpeech", "VoxCeleb", "AudioSet",
    "Penn Treebank", "CoNLL", "OntoNotes",
    "MS MARCO", "Natural Questions", "TriviaQA",
    "arXiv", "PubMed", "S2ORC",
    # From our corpus
    "MulTTiPop", "ClinicalBench",
]

# Mathematical surnames frequently misclassified as PERSON by spaCy in academic text
MATH_SURNAMES: set[str] = {
    # Classical mathematicians whose names appear as math terms
    "euler", "maruyama", "wasserstein", "lipschitz", "gaussian", "laplacian",
    "jacobian", "hessian", "lagrangian", "hamiltonian", "fourier", "bayes",
    "bayesian", "poisson", "dirichlet", "bernoulli", "markov", "riemann",
    "taylor", "newton", "kolmogorov", "banach", "hilbert", "lebesgue",
    "brownian", "minkowski", "cauchy", "chebyshev", "lyapunov", "ito",
    "stratonovich", "fokker", "planck", "boltzmann", "stein", "langevin",
    "ornstein", "uhlenbeck", "wiener", "hausdorff", "frechet", "kullback",
    "leibler", "jensen", "bregman", "lipschitz",
    # Activation / normalisation names
    "relu", "gelu", "softmax", "sigmoid", "swish", "mish",
    # Common false-positive short/single tokens
    "et", "al", "fig", "eq", "ref", "sec", "tab", "appendix",
    # Math objects that look like names when capitalised
    "monte", "carlo", "carlo", "score", "xt", "xo", "zt", "qt",
    "since", "where", "while", "given", "thus", "hence", "proof",
}

KNOWN_CONCEPTS: list[str] = [
    "large language model", "LLM", "language model", "foundation model",
    "neural network", "deep learning", "machine learning",
    "natural language processing", "NLP", "computer vision", "CV",
    "multimodal", "multi-modal", "vision-language",
    "knowledge graph", "knowledge base", "ontology",
    "vector database", "vector store", "ChromaDB", "Chroma",
    "tokenization", "tokenizer", "vocabulary",
    "loss function", "objective function", "cross-entropy",
    "softmax", "sigmoid", "activation function", "ReLU", "GELU",
    "benchmark", "evaluation", "metric", "perplexity", "BLEU", "ROUGE",
    "F1", "accuracy", "recall", "precision",
    "weight matrix", "parameter", "gradient", "backpropagation",
    "stochastic gradient descent", "SGD", "Adam", "AdaGrad",
    "overfitting", "regularization", "generalization",
    "biomechanics", "pose estimation", "3D pose",
    "narrowband interference", "O-RAN", "channel estimation",
    "wildfire", "terrain model",
    "super weights", "outlier weights",
    "low-rank", "rank decomposition", "singular value decomposition", "SVD",
]
# fmt: on

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class EntityRecord:
    """A single extracted entity instance."""
    entity_id: str          # stable unique ID: "{type}::{normalised_name}"
    entity_type: str        # PAPER | AUTHOR | METHOD | DATASET | CONCEPT | INSTITUTION
    name: str               # canonical display name
    source_arxiv_ids: list[str] = field(default_factory=list)   # papers it appears in
    aliases: list[str] = field(default_factory=list)            # alternative spellings
    metadata: dict[str, Any] = field(default_factory=dict)      # type-specific extras


# ---------------------------------------------------------------------------
# Text normalisation helpers
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Lower-case + strip punctuation for entity deduplication keys."""
    return re.sub(r"\s+", " ", text.strip().lower().translate(
        str.maketrans("", "", string.punctuation)
    ))


def _make_id(entity_type: str, name: str) -> str:
    return f"{entity_type}::{_normalise(name)}"


def _safe_names(raw: list[str]) -> list[str]:
    """Filter out empty / single-character strings."""
    return [n for n in raw if n and len(n.strip()) > 1]


# ---------------------------------------------------------------------------
# Layer 1 — Metadata-based extraction (PAPER + AUTHOR)
# ---------------------------------------------------------------------------

def _extract_paper_and_authors(
    chunk: dict,
) -> list[EntityRecord]:
    """Extract PAPER and AUTHOR entities directly from chunk metadata."""
    records: list[EntityRecord] = []
    aid = chunk["arxiv_id"]

    # --- PAPER node ---
    paper_id = _make_id(PAPER, aid)
    records.append(EntityRecord(
        entity_id=paper_id,
        entity_type=PAPER,
        name=chunk.get("title", aid),
        source_arxiv_ids=[aid],
        metadata={
            "arxiv_id":         aid,
            "abs_url":          chunk.get("abs_url", ""),
            "primary_category": chunk.get("primary_category", ""),
            "published":        chunk.get("published", ""),
        },
    ))

    # --- AUTHOR nodes ---
    authors_raw = chunk.get("authors", [])
    if isinstance(authors_raw, str):
        try:
            authors_raw = json.loads(authors_raw)
        except json.JSONDecodeError:
            authors_raw = [authors_raw]

    for author in _safe_names(authors_raw):
        records.append(EntityRecord(
            entity_id=_make_id(AUTHOR, author),
            entity_type=AUTHOR,
            name=author.strip(),
            source_arxiv_ids=[aid],
            metadata={"affiliation": ""},
        ))

    return records


# ---------------------------------------------------------------------------
# Layer 2 + 3 — Rule-based + spaCy NER over chunk text
# ---------------------------------------------------------------------------

class _SpacyNEREngine:
    """Lazy-loading spaCy engine with EntityRuler for ML/NLP terms."""

    def __init__(self) -> None:
        self._nlp = None

    def _load(self):
        if self._nlp is not None:
            return

        try:
            import spacy
        except ImportError as exc:
            raise NERExtractionError(
                "spacy not installed. Run: pip install spacy && "
                "python -m spacy download en_core_web_sm"
            ) from exc

        # Load statistical model
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.info("en_core_web_sm not found — downloading …")
            from spacy.cli import download
            download("en_core_web_sm")
            nlp = spacy.load("en_core_web_sm")

        # Add EntityRuler BEFORE the statistical NER so our patterns win
        ruler = nlp.add_pipe("entity_ruler", before="ner")

        patterns: list[dict] = []

        for m in KNOWN_METHODS:
            patterns.append({"label": "METHOD",  "pattern": m})
            patterns.append({"label": "METHOD",  "pattern": m.lower()})

        for d in KNOWN_DATASETS:
            patterns.append({"label": "DATASET", "pattern": d})
            patterns.append({"label": "DATASET", "pattern": d.lower()})

        for c in KNOWN_CONCEPTS:
            patterns.append({"label": "CONCEPT", "pattern": c})
            patterns.append({"label": "CONCEPT", "pattern": c.lower()})

        ruler.add_patterns(patterns)
        self._nlp = nlp
        logger.info("spaCy NER engine loaded with %d custom patterns.", len(patterns))

    def extract(self, text: str, arxiv_id: str) -> list[EntityRecord]:
        """Run NER over text, return EntityRecord list."""
        self._load()

        # Truncate to spaCy's default max length (1M chars safe limit)
        doc = self._nlp(text[:100_000])

        records: list[EntityRecord] = []
        seen_ids: set[str] = set()

        spacy_label_map = {
            "PERSON":  AUTHOR,
            "ORG":     INSTITUTION,
            "PRODUCT": METHOD,
            "METHOD":  METHOD,
            "DATASET": DATASET,
            "CONCEPT": CONCEPT,
        }

        for ent in doc.ents:
            mapped_type = spacy_label_map.get(ent.label_)
            if mapped_type is None:
                continue

            name = ent.text.strip()
            name_lower = name.lower()

            # Filter very short or stopword tokens
            if len(name) <= 2 or name_lower in {"et", "al", "the", "a", "in"}:
                continue

            # Filter mathematical surnames falsely tagged as PERSON/AUTHOR
            if mapped_type == AUTHOR and name_lower in MATH_SURNAMES:
                continue

            # Heuristic: real author names must look like proper nouns.
            # Require: starts with capital, only letters/spaces/hyphens/apostrophes,
            # no digits or special chars, minimum 4 chars total.
            if mapped_type == AUTHOR:
                if not re.match(r"^[A-Z][a-zA-Z\s\-\.'àáâãäåæçèéêëìíîïðñòóôõöùúûüýÿ]+$", name):
                    continue
                if len(name) < 4:
                    continue
                # spaCy-derived names: require at least "First Last" format
                # (single-word capitalised tokens in academic text are almost always
                # mathematical terms, section headings, or acronyms — not people)
                words = name.strip().split()
                if len(words) < 2:
                    continue

            eid = _make_id(mapped_type, name)
            if eid in seen_ids:
                continue
            seen_ids.add(eid)

            records.append(EntityRecord(
                entity_id=eid,
                entity_type=mapped_type,
                name=name,
                source_arxiv_ids=[arxiv_id],
            ))

        return records


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class NERExtractorPipeline:
    """Extract named entities from paper chunks.

    Parameters
    ----------
    chunks_path:
        Path to chunked_data.json.
    paper_limit:
        If set, only process this many unique papers (for fast testing).
    """

    def __init__(
        self,
        chunks_path: Path = CHUNKS_JSON,
        paper_limit: int | None = None,
    ) -> None:
        self.chunks_path = chunks_path
        self.paper_limit = paper_limit
        self._spacy_engine = _SpacyNEREngine()

        logger.info(
            "NERExtractorPipeline init | paper_limit=%s", paper_limit
        )

    # ------------------------------------------------------------------

    def _load_chunks(self) -> dict[str, list[dict]]:
        """Load chunks grouped by arxiv_id, respecting paper_limit."""
        try:
            raw: list[dict] = json.loads(
                self.chunks_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise NERExtractionError(f"Cannot read '{self.chunks_path}': {exc}") from exc

        grouped: dict[str, list[dict]] = defaultdict(list)
        for c in raw:
            grouped[c["arxiv_id"]].append(c)

        if self.paper_limit:
            keys = list(grouped.keys())[: self.paper_limit]
            grouped = {k: grouped[k] for k in keys}

        logger.info(
            "Loaded %d chunks across %d papers.", len(raw), len(grouped)
        )
        return grouped

    # ------------------------------------------------------------------

    def run(self) -> dict[str, EntityRecord]:
        """Run the full NER extraction.

        Returns
        -------
        dict[str, EntityRecord]
            Map of entity_id → EntityRecord (deduplicated).
        """
        logger.info("=" * 60)
        logger.info("NER Extractor Pipeline — START")
        logger.info("=" * 60)

        grouped = self._load_chunks()

        # entity_id → EntityRecord (deduplicated across papers)
        entity_map: dict[str, EntityRecord] = {}

        def _merge(rec: EntityRecord) -> None:
            """Merge a new record into entity_map, accumulating source papers."""
            existing = entity_map.get(rec.entity_id)
            if existing is None:
                entity_map[rec.entity_id] = rec
            else:
                # Merge source_arxiv_ids
                for aid in rec.source_arxiv_ids:
                    if aid not in existing.source_arxiv_ids:
                        existing.source_arxiv_ids.append(aid)
                # Merge aliases
                for alias in rec.aliases:
                    if alias not in existing.aliases:
                        existing.aliases.append(alias)

        for paper_idx, (arxiv_id, chunks) in enumerate(grouped.items()):
            logger.info(
                "[%d/%d] Extracting entities: %s (%d chunks)",
                paper_idx + 1, len(grouped), arxiv_id, len(chunks),
            )

            # Layer 1: metadata (from first chunk that has it)
            first_chunk = chunks[0]
            for rec in _extract_paper_and_authors(first_chunk):
                _merge(rec)

            # Layer 2+3: text-based NER (run on concatenated chunk texts)
            # Concatenate all chunks for this paper (capped at 20_000 chars
            # for speed — captures intro + methods sections which are richest)
            combined_text = " ".join(c["text"] for c in chunks)[:20_000]

            try:
                for rec in self._spacy_engine.extract(combined_text, arxiv_id):
                    _merge(rec)
            except Exception as exc:
                logger.warning(
                    "spaCy extraction failed for %s: %s", arxiv_id, exc
                )

        # Count by type
        counts: dict[str, int] = defaultdict(int)
        for rec in entity_map.values():
            counts[rec.entity_type] += 1

        logger.info("=" * 60)
        logger.info(
            "NER Extractor Pipeline — DONE | total_entities=%d | %s",
            len(entity_map),
            " | ".join(f"{k}={v}" for k, v in sorted(counts.items())),
        )
        logger.info("=" * 60)

        return entity_map


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NER Extractor: extract entities from paper chunks."
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Process all papers. Default is first 3 (test mode).",
    )
    parser.add_argument(
        "--limit", type=int, default=3,
        help="Number of papers to process in test mode (default: 3).",
    )
    args = parser.parse_args()

    limit = None if args.all else args.limit
    pipeline = NERExtractorPipeline(paper_limit=limit)
    entities = pipeline.run()

    print(f"\n[OK] Extracted {len(entities)} unique entities.")
    by_type: dict[str, list] = defaultdict(list)
    for e in entities.values():
        by_type[e.entity_type].append(e.name)

    for etype, names in sorted(by_type.items()):
        print(f"\n  {etype} ({len(names)}):")
        for n in names[:8]:
            n_safe = n.encode("ascii", errors="replace").decode("ascii")
            print(f"    - {n_safe}")
        if len(names) > 8:
            print(f"    ... and {len(names)-8} more")
