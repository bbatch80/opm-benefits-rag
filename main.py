"""
FastAPI backend for FEHB Benefits Assistant.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from query import query, query_simple
from retriever import search, get_available_plans
from embeddings import get_collection_stats

app = FastAPI(
    title="FEHB Benefits Assistant API",
    description="RAG API for Federal Employee Health Benefits information",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class QueryRequest(BaseModel):
    question: str
    conversation_history: list[dict] | None = None
    top_k: int = 5
    min_relevance: float = 0.3
    plan_code: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    conversation_history: list[dict]


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    min_relevance: float = 0.3
    plan_code: str | None = None


class SearchResponse(BaseModel):
    results: list[dict]
    count: int


# Endpoints
@app.get("/")
async def root():
    """API root - returns basic info."""
    return {
        "name": "FEHB Benefits Assistant API",
        "version": "1.0.0",
        "endpoints": {
            "/query": "Answer questions with RAG",
            "/search": "Search for relevant chunks",
            "/plans": "List available plans",
            "/stats": "Collection statistics",
        },
    }


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Answer a question using RAG with conversation history.

    - **question**: The user's question
    - **conversation_history**: Optional list of previous messages
    - **top_k**: Number of sources to retrieve (default: 5)
    - **min_relevance**: Minimum relevance score (default: 0.3)
    - **plan_code**: Optional plan code to filter results
    """
    try:
        answer, sources, new_history = query(
            question=request.question,
            conversation_history=request.conversation_history,
            top_k=request.top_k,
            min_relevance=request.min_relevance,
            plan_code=request.plan_code,
        )

        return QueryResponse(
            answer=answer,
            sources=sources,
            conversation_history=new_history,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
async def search_endpoint(request: SearchRequest):
    """
    Search for relevant chunks without LLM answer generation.

    - **query**: The search query
    - **top_k**: Number of results to return (default: 5)
    - **min_relevance**: Minimum relevance score (default: 0.3)
    - **plan_code**: Optional plan code to filter results
    """
    try:
        results = search(
            query=request.query,
            top_k=request.top_k,
            min_relevance=request.min_relevance,
            plan_code=request.plan_code,
        )

        return SearchResponse(results=results, count=len(results))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/plans")
async def list_plans():
    """List all available plans in the knowledge base."""
    try:
        plans = get_available_plans()
        return {"plans": plans, "count": len(plans)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def collection_stats():
    """Get statistics about the knowledge base."""
    try:
        stats = get_collection_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
