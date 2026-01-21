"""
Embeddings module - Chunks documents and stores them in ChromaDB with plan metadata.
"""

import os
import hashlib
from pathlib import Path

import chromadb
from openai import OpenAI
from dotenv import load_dotenv

from scraper import load_documents, DATA_DIR

load_dotenv()

# Configuration
CHUNK_SIZE = 900  # Characters per chunk (800-1000 for policy content)
CHUNK_OVERLAP = 150  # Overlap between chunks
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
COLLECTION_NAME = "fehb_benefits"

# Paths
BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "chroma_db"

# Initialize clients
client = OpenAI()
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks, trying to break at sentence boundaries.

    Args:
        text: The text to chunk
        chunk_size: Target size for each chunk
        overlap: Number of characters to overlap between chunks

    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # If not at the end, try to break at a sentence boundary
        if end < len(text):
            # Look for sentence endings in the last 20% of the chunk
            search_start = end - int(chunk_size * 0.2)
            search_text = text[search_start:end]

            # Find the last sentence-ending punctuation
            best_break = -1
            for punct in [". ", ".\n", "? ", "?\n", "! ", "!\n"]:
                pos = search_text.rfind(punct)
                if pos > best_break:
                    best_break = pos

            if best_break > 0:
                end = search_start + best_break + 1  # Include the punctuation

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move start position, accounting for overlap
        start = end - overlap if end < len(text) else end

    return chunks


def generate_chunk_id(text: str, metadata: dict) -> str:
    """Generate a unique ID for a chunk based on content and metadata."""
    content = f"{metadata.get('plan_code', '')}:{metadata.get('page', '')}:{metadata.get('chunk_index', '')}:{text[:200]}"
    return hashlib.md5(content.encode()).hexdigest()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of texts.

    Args:
        texts: List of text strings to embed

    Returns:
        List of embedding vectors
    """
    # Process in batches of 100 to avoid rate limits
    batch_size = 100
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(embeddings)
        print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks")

    return all_embeddings


def process_documents(documents: list[dict]) -> list[dict]:
    """
    Process raw documents into chunks with metadata.

    Args:
        documents: List of raw documents from scraper

    Returns:
        List of chunks with metadata
    """
    chunks = []

    for doc in documents:
        text_chunks = chunk_text(doc["text"])

        for i, chunk_content in enumerate(text_chunks):
            metadata = {
                "plan_name": doc.get("plan_name") or "General FEHB",
                "plan_code": doc.get("plan_code") or "general",
                "plan_type": doc.get("plan_type") or "Information",
                "year": doc.get("year") or 2025,
                "source_type": doc.get("source_type", "unknown"),
                "source_url": doc.get("source_url", ""),
                "page": doc.get("page", 0),
                "chunk_index": i,
            }

            # Add topic for web pages
            if doc.get("topic"):
                metadata["topic"] = doc["topic"]

            chunk_id = generate_chunk_id(chunk_content, metadata)

            chunks.append({
                "id": chunk_id,
                "text": chunk_content,
                "metadata": metadata,
            })

    return chunks


def get_or_create_collection():
    """Get or create the ChromaDB collection."""
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "FEHB Benefits content for RAG"},
    )


def store_chunks(chunks: list[dict]):
    """
    Store chunks in ChromaDB with embeddings.

    Args:
        chunks: List of chunks with id, text, and metadata
    """
    collection = get_or_create_collection()

    # Check which chunks already exist
    existing_ids = set()
    if collection.count() > 0:
        # Get all existing IDs
        all_data = collection.get()
        existing_ids = set(all_data["ids"])

    # Filter to only new chunks
    new_chunks = [c for c in chunks if c["id"] not in existing_ids]

    if not new_chunks:
        print("No new chunks to add")
        return

    print(f"Adding {len(new_chunks)} new chunks (skipping {len(chunks) - len(new_chunks)} existing)")

    # Generate embeddings
    print("Generating embeddings...")
    texts = [c["text"] for c in new_chunks]
    embeddings = embed_texts(texts)

    # Prepare data for ChromaDB
    ids = [c["id"] for c in new_chunks]
    metadatas = [c["metadata"] for c in new_chunks]

    # Add to collection in batches
    batch_size = 100
    for i in range(0, len(new_chunks), batch_size):
        end = min(i + batch_size, len(new_chunks))
        collection.add(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            documents=texts[i:end],
            metadatas=metadatas[i:end],
        )
        print(f"  Stored {end}/{len(new_chunks)} chunks")

    print(f"Total chunks in collection: {collection.count()}")


def clear_collection():
    """Clear all data from the collection."""
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
        print(f"Deleted collection: {COLLECTION_NAME}")
    except Exception:
        print(f"Collection {COLLECTION_NAME} does not exist")


def get_collection_stats() -> dict:
    """Get statistics about the stored chunks."""
    collection = get_or_create_collection()
    count = collection.count()

    if count == 0:
        return {"total_chunks": 0}

    # Get metadata to compute stats
    all_data = collection.get()
    metadatas = all_data["metadatas"]

    plans = {}
    sources = {}

    for meta in metadatas:
        plan = meta.get("plan_name", "Unknown")
        source = meta.get("source_type", "unknown")

        plans[plan] = plans.get(plan, 0) + 1
        sources[source] = sources.get(source, 0) + 1

    return {
        "total_chunks": count,
        "by_plan": dict(sorted(plans.items(), key=lambda x: -x[1])),
        "by_source": sources,
    }


def run_embedding_pipeline():
    """Run the full embedding pipeline."""
    print("=== Loading Documents ===")
    documents = load_documents()

    if not documents:
        print("No documents found. Run scraper.py first.")
        return

    print(f"Loaded {len(documents)} documents")

    print("\n=== Processing into Chunks ===")
    chunks = process_documents(documents)
    print(f"Created {len(chunks)} chunks")

    print("\n=== Storing in ChromaDB ===")
    store_chunks(chunks)

    print("\n=== Collection Stats ===")
    stats = get_collection_stats()
    print(f"Total chunks: {stats['total_chunks']}")
    print("\nChunks by plan:")
    for plan, count in stats.get("by_plan", {}).items():
        print(f"  {plan}: {count}")
    print("\nChunks by source:")
    for source, count in stats.get("by_source", {}).items():
        print(f"  {source}: {count}")


if __name__ == "__main__":
    run_embedding_pipeline()
