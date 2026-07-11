"""
api/routes/insights_routes.py
--------------------------------
FastAPI routes exposing Graph ML (related papers) and Topic Modeling
results. Follows the same pattern as api/routes/query_routes.py.

Endpoints
---------
GET /api/related/{arxiv_id}?top_k=5
    Returns papers most similar to the given arXiv id, per the Node2Vec
    graph embedding space.

GET /api/topics
    Returns all discovered BERTopic topics with keywords and representative
    papers.
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

try:
    from src.pipeline.logger import get_logger
except ImportError:
    from src.logger import get_logger

from src.components.graph_ml import GraphMLPipeline
from src.components.topic_modeling import get_topics as _get_topics
from src.exception import GraphMLError, TopicModelingError

logger = get_logger(__name__)
router = APIRouter()

# Loaded lazily on first request rather than at import time — Graph ML
# embeddings are only needed if someone actually hits /related.
_graph_ml_pipeline: Optional[GraphMLPipeline] = None


def _get_graph_ml_pipeline() -> GraphMLPipeline:
    global _graph_ml_pipeline
    if _graph_ml_pipeline is None:
        _graph_ml_pipeline = GraphMLPipeline()
    return _graph_ml_pipeline


class RelatedPaperModel(BaseModel):
    arxiv_id: Optional[str]
    title: str
    similarity: float


class RelatedPapersResponse(BaseModel):
    arxiv_id: str
    related: List[RelatedPaperModel]


class TopicModel(BaseModel):
    topic_id: int
    count: int
    keywords: List[str]
    representative_papers: List[dict]


class TopicsResponse(BaseModel):
    topics: List[TopicModel]


@router.get("/related/{arxiv_id}", response_model=RelatedPapersResponse)
async def get_related_papers(arxiv_id: str, top_k: int = 5):
    """Return papers related to `arxiv_id` via the knowledge-graph embedding space."""
    try:
        pipeline = _get_graph_ml_pipeline()
        related = pipeline.get_related_papers(arxiv_id, top_k=top_k)
        return RelatedPapersResponse(arxiv_id=arxiv_id, related=related)
    except GraphMLError as e:
        logger.error(f"Graph ML lookup failed for '{arxiv_id}': {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in /related/{arxiv_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/topics", response_model=TopicsResponse)
async def get_topics():
    """Return all discovered BERTopic topics."""
    try:
        topics = _get_topics()
        return TopicsResponse(topics=topics)
    except TopicModelingError as e:
        logger.error(f"Topic modeling lookup failed: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in /topics: {e}")
        raise HTTPException(status_code=500, detail=str(e))