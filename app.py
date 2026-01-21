"""
Streamlit Chat UI for FEHB Benefits Assistant.
"""

import streamlit as st
from query import query, clear_history
from retriever import get_available_plans

# Page configuration
st.set_page_config(
    page_title="FEHB Benefits Assistant",
    page_icon="🏥",
    layout="wide",
)

# Initialize session state
if "conversation" not in st.session_state:
    st.session_state.conversation = []
if "messages" not in st.session_state:
    st.session_state.messages = []  # For display (includes sources)

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")

    # Plan filter
    plans = get_available_plans()
    plan_options = ["All Plans"] + [f"{p['plan_name']} ({p['plan_code']})" for p in plans]
    selected_plan = st.selectbox("Filter by Plan", plan_options)

    # Extract plan code if a specific plan is selected
    plan_code = None
    if selected_plan != "All Plans":
        plan_code = selected_plan.split("(")[-1].rstrip(")")

    # Retrieval settings
    st.subheader("Retrieval Settings")
    top_k = st.slider("Number of sources", 3, 10, 5)
    min_relevance = st.slider("Minimum relevance", 0.1, 0.5, 0.3)

    # Clear conversation
    if st.button("🗑️ Clear Conversation"):
        st.session_state.conversation = []
        st.session_state.messages = []
        st.rerun()

    # Info
    st.divider()
    st.caption(
        """**About this assistant**

This assistant answers questions about Federal Employee Health Benefits (FEHB)
using official plan brochures and OPM resources.

It cannot:
- Make enrollment changes
- Access your personal data
- Provide medical advice
"""
    )

# Main content
st.title("🏥 FEHB Benefits Assistant")
st.caption("Ask questions about Federal Employee Health Benefits plans")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show sources for assistant messages
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📚 Sources"):
                for source in message["sources"]:
                    page_info = f", p.{source['page']}" if source.get("page") else ""
                    st.markdown(
                        f"- **{source['plan_name']}**{page_info} "
                        f"(relevance: {source['relevance']:.0%})"
                    )

# Chat input
if prompt := st.chat_input("Ask about FEHB benefits..."):
    # Add user message to display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get response
    with st.chat_message("assistant"):
        with st.spinner("Searching benefits information..."):
            answer, sources, new_history = query(
                question=prompt,
                conversation_history=st.session_state.conversation,
                top_k=top_k,
                min_relevance=min_relevance,
                plan_code=plan_code,
            )

            # Update conversation history
            st.session_state.conversation = new_history

            # Display answer
            st.markdown(answer)

            # Show sources
            if sources:
                with st.expander("📚 Sources"):
                    for source in sources:
                        page_info = f", p.{source['page']}" if source.get("page") else ""
                        st.markdown(
                            f"- **{source['plan_name']}**{page_info} "
                            f"(relevance: {source['relevance']:.0%})"
                        )

    # Add assistant message to display
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

# Example questions (shown when no conversation)
if not st.session_state.messages:
    st.divider()
    st.subheader("Example Questions")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
**General FEHB:**
- What is the FEHB program?
- Who is eligible for FEHB?
- When is Open Season?

**Coverage:**
- What is a deductible?
- How do copays work?
- What's the difference between HMO and PPO?
"""
        )

    with col2:
        st.markdown(
            """
**Plan-Specific:**
- What mental health benefits does GEHA offer?
- What is the prescription drug coverage for Blue Cross?
- Which plans have the lowest out-of-pocket maximum?

**Comparisons:**
- Compare deductibles across plans
- Which plans cover weight loss programs?
"""
        )
