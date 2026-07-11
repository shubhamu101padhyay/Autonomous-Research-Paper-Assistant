"""
src/components/relation_extractor.py
--------------------------------------
Phase 3 Step 1 — Relation Extraction: identify edges between NER entities.

Relation Types
--------------
  (AUTHOR)      -[WROTE]->            (PAPER)       metadata-derived, exact
  (PAPER)       -[USES]->             (METHOD)      pattern-matched in text
  (PAPER)       -[EVALUATES_ON]->     (DATASET)     pattern-matched in text
  (PAPER)       -[INTRODUCES]->       (METHOD/CONCEPT)  "we propose/introduce"
  (PAPER)       -[DISCUSSES]->        (CONCEPT)     co-occurrence-based
  (METHOD)      -[RELATED_TO]->       (METHOD)      same-sentence co-occurrence
  (PAPER)       -[CITES_CONCEPT]->    (CONCEPT)     loose association

Extraction Strategy
-------------------
Three passes per paper:

  Pass 1 — Metadata pass (no text needed):
      AUTHOR -[WROTE]-> PAPER for every author in metadata. 100% precision.

  Pass 2 — Sentence-level pattern matching:
      Each chunk is split into sentences. Regex patterns fire on sentences
      containing known entity names. Patterns are grouped by relation type:
        USES:         "use(s|d|ing)", "employ", "apply", "adopt", "leverage"
        EVALUATES_ON: "evaluate(d)? on", "tested on", "benchmark(ed)? on",
                      "experiment(s|ed)? on", "results on"
        INTRODUCES:   "propose(s|d)", "introduce(s|d)", "present(s|ed)",
                      "novel", "new method", "our approach", "we develop"

  Pass 3 — Sentence-level co-occurrence:
      If two METHOD or CONCEPT entities appear in the same sentence
      (not merely the same chunk) they get a RELATED_TO edge.
      This is intentionally coarse — it will be refined later with Neo4j
      graph traversal or a stronger LLM.

Output Schema (graph_data.json)
--------------------------------
{
  "nodes": [
    {
      "entity_id": "PAPER::2607.08754",
      "entity_type": "PAPER",
      "name": "SLORR: Simple and Efficient In-Training Low-Rank Regularization",
      "source_arxiv_ids": ["2607.08754"],
      "metadata": {...}
    }, ...
  ],
  "edges": [
    {
      "edge_id": "edge_0001",
      "source_id": "AUTHOR::yue guo",
      "target_id": "PAPER::2607.08754",
      "relation": "WROTE",
      "confidence": 1.0,
      "evidence": "metadata",
      "source_arxiv_id": "2607.08754"
    }, ...
  ],
  "stats": { "nodes": N, "edges": M, "papers_processed": K }
}

Usage
-----
    python -m src.components.relation_extractor         # 3-paper test
    python -m src.components.relation_extractor --all   # all papers
"""

from __future__ import annotations

import argparse
import json
import re
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.exception import NERExtractionError
from src.logger import get_logger
from src.components.ner_extractor import (
    NERExtractorPipeline,
    EntityRecord,
    PAPER, AUTHOR, METHOD, DATASET, CONCEPT, INSTITUTION,
    _make_id, _normalise,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CHUNKS_JSON: Path = PROJECT_ROOT / "artifacts" / "processed_chunks" / "chunked_data.json"
KG_EXPORTS_DIR: Path = PROJECT_ROOT / "artifacts" / "kg_exports"
GRAPH_JSON: Path = KG_EXPORTS_DIR / "graph_data.json"

# ---------------------------------------------------------------------------
# Relation type constants
# ---------------------------------------------------------------------------
WROTE           = "WROTE"
USES            = "USES"
EVALUATES_ON    = "EVALUATES_ON"
INTRODUCES      = "INTRODUCES"
DISCUSSES       = "DISCUSSES"
RELATED_TO      = "RELATED_TO"
CITES_CONCEPT   = "CITES_CONCEPT"

# ---------------------------------------------------------------------------
# Relation patterns (compiled once at module load)
# ---------------------------------------------------------------------------

_PAT_USES = re.compile(
    r"\b(use[sd]?|uses|using|employs?|employ(?:ed|ing)|apply|appl(?:ies|ied|ying)|"
    r"adopt(?:s|ed|ing)?|leverage[sd]?|leveraging|build(?:s|ing)? on|based on|"
    r"built on|rely on|relies on|relying on|incorporat(?:e|es|ed|ing))\b",
    re.IGNORECASE,
)

_PAT_EVALUATES = re.compile(
    r"\b(evaluat(?:e|es|ed|ion|ing)|test(?:ed|s|ing)? on|benchmark(?:ed|s|ing)? on|"
    r"experiment(?:s|ed|ing)? on|results? on|performance on|report(?:s|ed)? on|"
    r"assess(?:es|ed|ing)?)\b",
    re.IGNORECASE,
)

_PAT_INTRODUCES = re.compile(
    r"\b(propos(?:e|es|ed|ing|al)|introduc(?:e|es|ed|ing)|present(?:s|ed|ing)?|"
    r"develop(?:s|ed|ing)?|design(?:s|ed|ing)?|novel|new (?:method|approach|framework|"
    r"model|architecture)|our (?:method|approach|framework|model|system)|"
    r"we (?:propos|introduc|present|develop|design))\b",
    re.IGNORECASE,
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class EdgeRecord:
    """A directed relationship between two entities."""
    edge_id: str
    source_id: str          # entity_id of the source node
    target_id: str          # entity_id of the target node
    relation: str           # WROTE | USES | EVALUATES_ON | INTRODUCES | ...
    confidence: float       # 0.0–1.0
    evidence: str           # "metadata" | sentence snippet
    source_arxiv_id: str    # which paper this edge was found in


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _new_edge(
    source_id: str,
    target_id: str,
    relation: str,
    confidence: float,
    evidence: str,
    arxiv_id: str,
) -> EdgeRecord:
    return EdgeRecord(
        edge_id=f"edge_{uuid.uuid4().hex[:8]}",
        source_id=source_id,
        target_id=target_id,
        relation=relation,
        confidence=confidence,
        evidence=evidence[:200],   # cap evidence string length
        source_arxiv_id=arxiv_id,
    )


def _entities_in_sentence(
    sentence: str,
    entity_map: dict[str, EntityRecord],
    target_types: set[str],
) -> list[EntityRecord]:
    """Return entities whose names appear in the sentence."""
    sent_lower = sentence.lower()
    found: list[EntityRecord] = []
    for eid, rec in entity_map.items():
        if rec.entity_type not in target_types:
            continue
        if _normalise(rec.name) in sent_lower:
            found.append(rec)
    return found


# ---------------------------------------------------------------------------
# Pass 1 — Metadata-based AUTHOR -[WROTE]-> PAPER
# ---------------------------------------------------------------------------

def _extract_wrote_edges(
    paper_rec: EntityRecord,
    author_recs: list[EntityRecord],
    arxiv_id: str,
) -> list[EdgeRecord]:
    edges: list[EdgeRecord] = []
    for author in author_recs:
        if arxiv_id in author.source_arxiv_ids:
            edges.append(_new_edge(
                source_id=author.entity_id,
                target_id=paper_rec.entity_id,
                relation=WROTE,
                confidence=1.0,
                evidence="metadata",
                arxiv_id=arxiv_id,
            ))
    return edges


# ---------------------------------------------------------------------------
# Pass 2 — Sentence-level pattern matching
# ---------------------------------------------------------------------------

def _extract_pattern_edges(
    sentences: list[str],
    paper_entity_id: str,
    arxiv_id: str,
    entity_map: dict[str, EntityRecord],
) -> list[EdgeRecord]:
    """Fire relation patterns against individual sentences."""
    edges: list[EdgeRecord] = []
    seen_pairs: set[tuple[str, str, str]] = set()   # (src, tgt, rel) dedup

    def _add_if_new(src: str, tgt: str, rel: str, conf: float, ev: str):
        key = (src, tgt, rel)
        if key not in seen_pairs:
            seen_pairs.add(key)
            edges.append(_new_edge(src, tgt, rel, conf, ev, arxiv_id))

    for sent in sentences:
        sent_stripped = sent.strip()
        if len(sent_stripped) < 20:
            continue

        # ---- USES: PAPER uses METHOD ----
        if _PAT_USES.search(sent_stripped):
            methods = _entities_in_sentence(sent_stripped, entity_map, {METHOD})
            for m in methods:
                _add_if_new(paper_entity_id, m.entity_id, USES, 0.75, sent_stripped)

        # ---- EVALUATES_ON: PAPER evaluates on DATASET ----
        if _PAT_EVALUATES.search(sent_stripped):
            datasets = _entities_in_sentence(sent_stripped, entity_map, {DATASET})
            for d in datasets:
                _add_if_new(paper_entity_id, d.entity_id, EVALUATES_ON, 0.75, sent_stripped)

        # ---- INTRODUCES: PAPER introduces METHOD or CONCEPT ----
        if _PAT_INTRODUCES.search(sent_stripped):
            targets = _entities_in_sentence(
                sent_stripped, entity_map, {METHOD, CONCEPT}
            )
            for t in targets:
                _add_if_new(paper_entity_id, t.entity_id, INTRODUCES, 0.70, sent_stripped)

        # ---- DISCUSSES: PAPER discusses CONCEPT (loose association) ----
        concepts = _entities_in_sentence(sent_stripped, entity_map, {CONCEPT})
        for c in concepts:
            _add_if_new(paper_entity_id, c.entity_id, DISCUSSES, 0.55, sent_stripped[:80])

    return edges


# ---------------------------------------------------------------------------
# Pass 3 — Same-sentence METHOD/CONCEPT co-occurrence → RELATED_TO
# ---------------------------------------------------------------------------

def _extract_cooccurrence_edges(
    sentences: list[str],
    arxiv_id: str,
    entity_map: dict[str, EntityRecord],
) -> list[EdgeRecord]:
    edges: list[EdgeRecord] = []
    seen_pairs: set[tuple[str, str]] = set()

    for sent in sentences:
        ents = _entities_in_sentence(sent, entity_map, {METHOD, CONCEPT})
        if len(ents) < 2:
            continue
        for i in range(len(ents)):
            for j in range(i + 1, len(ents)):
                a, b = ents[i], ents[j]
                if a.entity_id == b.entity_id:
                    continue
                # Always use sorted pair to avoid (A,B) and (B,A) duplicates
                pair = tuple(sorted([a.entity_id, b.entity_id]))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    edges.append(_new_edge(
                        source_id=a.entity_id,
                        target_id=b.entity_id,
                        relation=RELATED_TO,
                        confidence=0.50,
                        evidence=sent.strip()[:120],
                        arxiv_id=arxiv_id,
                    ))

    return edges


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class RelationExtractorPipeline:
    """Extract relations between entities and export graph_data.json.

    Parameters
    ----------
    paper_limit:
        Process only the first N unique papers. None = all.
    min_confidence:
        Edges below this threshold are dropped from the export.
    """

    def __init__(
        self,
        paper_limit: int | None = None,
        min_confidence: float = 0.5,
    ) -> None:
        self.paper_limit = paper_limit
        self.min_confidence = min_confidence

        logger.info(
            "RelationExtractorPipeline init | paper_limit=%s | min_confidence=%.2f",
            paper_limit, min_confidence,
        )

    # ------------------------------------------------------------------

    def _load_chunks_by_paper(self) -> dict[str, list[dict]]:
        try:
            raw: list[dict] = json.loads(
                CHUNKS_JSON.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise NERExtractionError(f"Cannot read chunks: {exc}") from exc

        grouped: dict[str, list[dict]] = defaultdict(list)
        for c in raw:
            grouped[c["arxiv_id"]].append(c)

        if self.paper_limit:
            keys = list(grouped.keys())[: self.paper_limit]
            grouped = {k: grouped[k] for k in keys}

        return grouped

    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Run NER + relation extraction, save graph_data.json.

        Returns
        -------
        dict with keys "nodes", "edges", "stats"
        """
        logger.info("=" * 60)
        logger.info("Relation Extractor Pipeline — START")
        logger.info("=" * 60)

        # Step 1: NER
        ner = NERExtractorPipeline(paper_limit=self.paper_limit)
        entity_map: dict[str, EntityRecord] = ner.run()

        # Step 2: Load chunks for relation extraction
        grouped = self._load_chunks_by_paper()

        all_edges: list[EdgeRecord] = []
        seen_edge_pairs: set[tuple[str, str, str]] = set()

        def _upsert_edge(edge: EdgeRecord):
            key = (edge.source_id, edge.target_id, edge.relation)
            if key not in seen_edge_pairs and edge.confidence >= self.min_confidence:
                # Verify both endpoints exist in entity_map
                if edge.source_id in entity_map and edge.target_id in entity_map:
                    seen_edge_pairs.add(key)
                    all_edges.append(edge)

        for paper_idx, (arxiv_id, chunks) in enumerate(grouped.items()):
            logger.info(
                "[%d/%d] Extracting relations: %s",
                paper_idx + 1, len(grouped), arxiv_id,
            )

            # Identify paper + author entity records for this paper
            paper_eid = _make_id(PAPER, arxiv_id)
            paper_rec = entity_map.get(paper_eid)
            if paper_rec is None:
                logger.warning("Paper entity not found for %s — skipping.", arxiv_id)
                continue

            author_recs = [
                r for r in entity_map.values()
                if r.entity_type == AUTHOR and arxiv_id in r.source_arxiv_ids
            ]

            # Pass 1: WROTE edges
            for edge in _extract_wrote_edges(paper_rec, author_recs, arxiv_id):
                _upsert_edge(edge)

            # Build sentence corpus for this paper
            combined = " ".join(c["text"] for c in chunks)[:30_000]
            sentences = _SENT_SPLIT.split(combined)

            # Pass 2: Pattern-based edges
            for edge in _extract_pattern_edges(
                sentences, paper_eid, arxiv_id, entity_map
            ):
                _upsert_edge(edge)

            # Pass 3: Co-occurrence edges
            for edge in _extract_cooccurrence_edges(
                sentences, arxiv_id, entity_map
            ):
                _upsert_edge(edge)

            logger.info(
                "  %s → running total edges: %d", arxiv_id, len(all_edges)
            )

        # Build output payload
        nodes = [asdict(rec) for rec in entity_map.values()]
        edges = [asdict(e) for e in all_edges]

        # Count relation types
        rel_counts: dict[str, int] = defaultdict(int)
        for e in all_edges:
            rel_counts[e.relation] += 1

        stats = {
            "nodes":              len(nodes),
            "edges":              len(edges),
            "papers_processed":   len(grouped),
            "relation_breakdown": dict(sorted(rel_counts.items())),
        }

        graph_data = {"nodes": nodes, "edges": edges, "stats": stats}

        # Persist
        KG_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        GRAPH_JSON.write_text(
            json.dumps(graph_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Saved graph_data.json | %s", stats)

        logger.info("=" * 60)
        logger.info(
            "Relation Extractor Pipeline — DONE | nodes=%d | edges=%d",
            len(nodes), len(edges),
        )
        logger.info("=" * 60)

        return graph_data


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Relation Extractor: build KG nodes and edges."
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
    pipeline = RelationExtractorPipeline(paper_limit=limit)
    result = pipeline.run()

    stats = result["stats"]
    def _p(text: str) -> None:
        """ASCII-safe print for Windows cp1252 terminals."""
        import sys
        safe = text.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(
            sys.stdout.encoding or "utf-8"
        )
        print(safe)

    _p(f"\n[OK] Graph extraction complete.")
    _p(f"     Papers processed : {stats['papers_processed']}")
    _p(f"     Total nodes      : {stats['nodes']}")
    _p(f"     Total edges      : {stats['edges']}")
    _p(f"\n     Relation breakdown:")
    for rel, count in stats["relation_breakdown"].items():
        _p(f"       {rel:<20}: {count}")

    _p(f"\n--- Sample edges (first 5) ---")
    for edge in result["edges"][:5]:
        src = edge["source_id"].split("::")[-1][:35]
        tgt = edge["target_id"].split("::")[-1][:35]
        _p(f"  [{edge['relation']:<15}] {src} -> {tgt}  (conf={edge['confidence']:.2f})")

    _p(f"\n     Output: {GRAPH_JSON}")
