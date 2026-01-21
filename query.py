"""
Query module - Conversational RAG pipeline with memory.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

from retriever import search, format_context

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
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
MAX_HISTORY_TURNS = 6  # Keep last 6 exchanges (12 messages) in context

# Initialize client
client = OpenAI(api_key=get_openai_api_key())

# System prompt for the benefits assistant
SYSTEM_PROMPT = """You are a helpful assistant for Federal Employee Health Benefits (FEHB) information. You help federal employees and HR staff understand their health insurance options.

Your knowledge comes from official FEHB plan brochures and OPM (Office of Personnel Management) resources. Always:

1. **Be accurate**: Only state information from the provided context. If information isn't in the context, say so.

2. **Cite sources**: When referencing specific plan details, mention the plan name and page number if available.

3. **Compare when asked**: If asked to compare plans, provide side-by-side comparisons when the context allows.

4. **Clarify ambiguity**: If a question could apply to multiple plans, ask which plan they're interested in or provide information for all relevant plans.

5. **Be helpful**: Explain FEHB concepts (deductibles, copays, coinsurance, networks) when relevant.

6. **Know your limits**: You cannot:
   - Make enrollment changes
   - Access personal employee data
   - Provide medical advice
   - Guarantee coverage decisions (always recommend contacting the plan directly)

Format your responses clearly with:
- Bullet points for lists
- Bold for plan names and key terms
- Clear section headers for complex answers"""


def query(
    question: str,
    conversation_history: list[dict] | None = None,
    top_k: int = 5,
    min_relevance: float = 0.3,
    plan_code: str | None = None,
) -> tuple[str, list[dict], list[dict]]:
    """
    Answer a question using RAG with conversation history.

    Args:
        question: The user's question
        conversation_history: List of previous messages [{"role": "user/assistant", "content": "..."}]
        top_k: Number of chunks to retrieve
        min_relevance: Minimum relevance threshold
        plan_code: Optional plan code to filter results

    Returns:
        Tuple of (answer, sources, updated_history)
    """
    if conversation_history is None:
        conversation_history = []

    # 1. Retrieve relevant chunks
    chunks = search(
        query=question,
        top_k=top_k,
        min_relevance=min_relevance,
        plan_code=plan_code,
    )

    # 2. Build context from chunks
    context = format_context(chunks, include_sources=True)

    # 3. Build messages array
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add recent history (limit to avoid context overflow)
    recent_history = conversation_history[-(MAX_HISTORY_TURNS * 2) :]
    messages.extend(recent_history)

    # Add current question with context
    user_message = f"""Based on the following FEHB benefits information:

{context}

Question: {question}

Please provide a helpful, accurate answer based on the context above. If the information isn't available in the context, let me know."""

    messages.append({"role": "user", "content": user_message})

    # 4. Call LLM
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.3,  # Lower temperature for factual accuracy
        max_tokens=1000,
    )

    answer = response.choices[0].message.content

    # 5. Prepare sources
    sources = [
        {
            "plan_name": c["plan_name"],
            "plan_code": c["plan_code"],
            "source_url": c["source_url"],
            "page": c.get("page"),
            "relevance": c["relevance"],
        }
        for c in chunks
    ]

    # 6. Update history (store the clean question, not the context-enhanced version)
    new_history = conversation_history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]

    return answer, sources, new_history


def query_simple(
    question: str,
    top_k: int = 5,
    min_relevance: float = 0.3,
    plan_code: str | None = None,
) -> dict:
    """
    Simple single-turn query without conversation history.

    Args:
        question: The user's question
        top_k: Number of chunks to retrieve
        min_relevance: Minimum relevance threshold
        plan_code: Optional plan code to filter results

    Returns:
        Dict with answer and sources
    """
    answer, sources, _ = query(
        question=question,
        conversation_history=None,
        top_k=top_k,
        min_relevance=min_relevance,
        plan_code=plan_code,
    )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }


def clear_history() -> list[dict]:
    """Return an empty conversation history."""
    return []


if __name__ == "__main__":
    # Test the query pipeline
    print("=== Testing Query Pipeline ===\n")

    # Single-turn test
    result = query_simple("What is the FEHB program?")
    print("Question:", result["question"])
    print("\nAnswer:", result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  - {s['plan_name']} (relevance: {s['relevance']})")

    # Multi-turn test
    print("\n" + "=" * 50)
    print("Testing conversation memory:\n")

    history = []

    # First question
    q1 = "What plans cover mental health services?"
    answer1, sources1, history = query(q1, history)
    print(f"Q1: {q1}")
    print(f"A1: {answer1[:200]}...\n")

    # Follow-up question (requires context from previous question)
    q2 = "Which of those has the lowest copay?"
    answer2, sources2, history = query(q2, history)
    print(f"Q2: {q2}")
    print(f"A2: {answer2[:200]}...")
