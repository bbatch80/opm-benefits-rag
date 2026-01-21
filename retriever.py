"""
Retriever module - Vector search with optional plan filtering.
"""

import os
from pathlib import Path

import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


def get_openai_api_key() -> str:
    """Get API key from Streamlit secrets or environment."""
    try:
        import streamlit as st
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass
    return os.getenv("OPENAI_API_KEY")


# Configuration
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
COLLECTION_NAME = "fehb_benefits"

# Paths
BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "chroma_db"

# Initialize clients
client = OpenAI(api_key=get_openai_api_key())
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def embed_query(query: str) -> list[float]:
    """
    Generate embedding for a search query.

    Args:
        query: The search query text

    Returns:
        Embedding vector
    """
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query,
    )
    return response.data[0].embedding


def search(
    query: str,
    top_k: int = 5,
    min_relevance: float = 0.3,
    plan_code: str | None = None,
    plan_name: str | None = None,
    source_type: str | None = None,
) -> list[dict]:
    """
    Search for relevant chunks using semantic similarity.

    Args:
        query: The search query
        top_k: Number of results to return
        min_relevance: Minimum similarity score (0-1, higher is better)
        plan_code: Filter by specific plan code (e.g., "71-005")
        plan_name: Filter by plan name (partial match)
        source_type: Filter by source type ("brochure" or "web")

    Returns:
        List of relevant chunks with metadata and relevance scores
    """
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() == 0:
        return []

    # Build where clause for filtering
    where_clause = None
    filters = []

    if plan_code:
        filters.append({"plan_code": plan_code})
    if source_type:
        filters.append({"source_type": source_type})

    if len(filters) == 1:
        where_clause = filters[0]
    elif len(filters) > 1:
        where_clause = {"$and": filters}

    # Generate query embedding
    query_embedding = embed_query(query)

    # Search
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    # Process results
    chunks = []
    if results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            # ChromaDB returns L2 distance; convert to similarity score
            # Lower distance = higher similarity
            distance = results["distances"][0][i]
            # Approximate conversion: similarity ≈ 1 / (1 + distance)
            relevance = 1 / (1 + distance)

            if relevance >= min_relevance:
                metadata = results["metadatas"][0][i]
                chunks.append({
                    "text": doc,
                    "relevance": round(relevance, 3),
                    "plan_name": metadata.get("plan_name"),
                    "plan_code": metadata.get("plan_code"),
                    "plan_type": metadata.get("plan_type"),
                    "source_url": metadata.get("source_url"),
                    "source_type": metadata.get("source_type"),
                    "page": metadata.get("page"),
                })

    return chunks


def search_across_plans(
    query: str,
    top_k: int = 3,
    min_relevance: float = 0.3,
) -> dict[str, list[dict]]:
    """
    Search across all plans and group results by plan.

    Useful for comparison queries like "Which plans have the lowest deductible?"

    Args:
        query: The search query
        top_k: Number of results per plan
        min_relevance: Minimum similarity score

    Returns:
        Dict mapping plan names to their relevant chunks
    """
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() == 0:
        return {}

    # Get unique plan codes
    all_data = collection.get()
    plan_codes = set()
    for meta in all_data["metadatas"]:
        code = meta.get("plan_code")
        if code and code != "general":
            plan_codes.add(code)

    # Search each plan
    results_by_plan = {}
    for plan_code in plan_codes:
        chunks = search(
            query=query,
            top_k=top_k,
            min_relevance=min_relevance,
            plan_code=plan_code,
        )
        if chunks:
            plan_name = chunks[0]["plan_name"]
            results_by_plan[plan_name] = chunks

    return results_by_plan


def get_available_plans() -> list[dict]:
    """
    Get list of all available plans in the collection.

    Returns:
        List of dicts with plan_name and plan_code
    """
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() == 0:
        return []

    all_data = collection.get()
    plans = {}

    for meta in all_data["metadatas"]:
        code = meta.get("plan_code")
        name = meta.get("plan_name")
        if code and code != "general" and code not in plans:
            plans[code] = {
                "plan_code": code,
                "plan_name": name,
                "plan_type": meta.get("plan_type"),
            }

    return list(plans.values())


def format_context(chunks: list[dict], include_sources: bool = True) -> str:
    """
    Format retrieved chunks into context for the LLM.

    Args:
        chunks: List of chunk dictionaries
        include_sources: Whether to include source information

    Returns:
        Formatted context string
    """
    if not chunks:
        return "No relevant information found."

    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        if include_sources:
            source_info = f"[{chunk['plan_name']}"
            if chunk.get("page"):
                source_info += f", p.{chunk['page']}"
            source_info += "]"
            context_parts.append(f"{source_info}\n{chunk['text']}")
        else:
            context_parts.append(chunk["text"])

    return "\n\n---\n\n".join(context_parts)


if __name__ == "__main__":
    # Test search
    print("=== Testing Retriever ===\n")

    # Check available plans
    plans = get_available_plans()
    print(f"Available plans: {len(plans)}")
    for plan in plans[:5]:
        print(f"  - {plan['plan_name']} ({plan['plan_code']})")

    print("\n--- Test Search ---")
    test_query = "What is the deductible for prescription drugs?"
    results = search(test_query, top_k=3)

    print(f"Query: {test_query}")
    print(f"Results: {len(results)}")
    for r in results:
        print(f"\n[{r['plan_name']}, relevance: {r['relevance']}]")
        print(f"  {r['text'][:200]}...")
