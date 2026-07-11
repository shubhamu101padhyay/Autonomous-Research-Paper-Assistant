from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List

try:
    from src.pipeline.logger import get_logger
except ImportError:
    from src.logger import get_logger

from src.pipeline.graph_rag_pipeline import GraphRAGChain

logger = get_logger(__name__)
router = APIRouter()

# Initialize the chain once globally to avoid reloading models on every request.
logger.info("Initializing GraphRAGChain for FastAPI backend...")
try:
    rag_chain = GraphRAGChain()
except Exception as e:
    logger.error(f"Failed to initialize GraphRAGChain: {e}")
    rag_chain = None

class QueryRequest(BaseModel):
    query: str

class CitationModel(BaseModel):
    title: str
    arxiv_id: str
    authors: List[str]
    relevance_score: float

class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: List[CitationModel]
    graph_context: str
    num_chunks_retrieved: int

@router.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    if not rag_chain:
        raise HTTPException(status_code=500, detail="GraphRAG pipeline not initialized. Check server logs.")
        
    try:
        logger.info(f"API received query: {request.query}")
        response = rag_chain.query(request.query)
        
        citations = []
        for c in response.citations:
            citations.append(CitationModel(
                title=c.title,
                arxiv_id=c.arxiv_id,
                authors=c.authors,
                relevance_score=c.relevance_score
            ))
            
        graph_context = getattr(response, "graph_context", "No graph context available.")
        
        return QueryResponse(
            query=response.query,
            answer=response.answer,
            citations=citations,
            graph_context=graph_context,
            num_chunks_retrieved=response.num_chunks_retrieved
        )
    except Exception as e:
        logger.error(f"Error processing query via API: {e}")
        raise HTTPException(status_code=500, detail=str(e))
