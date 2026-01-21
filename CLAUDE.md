# OPM Benefits RAG Assistant

A conversational RAG assistant for OPM Federal Employee Health Benefits (FEHB) information.

## Target Users
1. **Internal employees** of federal health insurance providers - need policy details
2. **Federal workers** - choosing/understanding their health benefits

## Tech Stack
- **LLM:** GPT-4o-mini (OpenAI)
- **Embeddings:** text-embedding-3-small (OpenAI)
- **Vector DB:** ChromaDB (local)
- **UI:** Streamlit (conversational chat)
- **API:** FastAPI
- **Content:** FEHB plan brochures (PDF) + OPM website

## Architecture

```
PDF Brochures → Extract Text → Chunk (800-1000 chars) → Embed → ChromaDB
OPM Web Pages ↗                                                    ↓
                                                                   ↓
User Question → Embed Query → Retrieve (plan-aware) → LLM + Context + History → Answer
                                    ↑
                         Conversation Memory (session)
```

## Project Structure

```
opm-benefits-rag/
├── CLAUDE.md
├── requirements.txt
├── .env.example
├── .gitignore
├── app.py              # Streamlit conversational UI
├── main.py             # FastAPI backend
├── scraper.py          # PDF + web scraper for OPM content
├── embeddings.py       # Chunking + ChromaDB storage
├── retriever.py        # Vector search with plan filtering
├── query.py            # Conversational RAG pipeline
├── chroma_db/          # Vector store (gitignored)
└── pdfs/               # Downloaded PDFs (gitignored)
```

## Content Sources

### FEHB Plan Brochures (PDFs)
- **URL pattern**: `https://www.opm.gov/healthcare-insurance/healthcare/plan-information/plans/pdf/2026/brochures/{plan-code}.pdf`
- Metadata: plan_name, plan_code, plan_type (HMO/PPO/HDHP), year

### OPM Website
- Eligibility: https://www.opm.gov/healthcare-insurance/healthcare/eligibility/
- Enrollment: https://www.opm.gov/healthcare-insurance/healthcare/enrollment/
- Plan types: https://www.opm.gov/healthcare-insurance/healthcare/plan-information/plan-types/

## Key Features
- **Conversational memory**: Session-based chat history
- **Plan-aware retrieval**: Filter by specific plan code
- **Source citations**: Link back to PDF page/section
- **Larger chunks**: 800-1000 chars for policy content

## Commands
```bash
# Install dependencies
pip install -r requirements.txt

# Download and ingest content
python scraper.py
python embeddings.py

# Run Streamlit UI
streamlit run app.py

# Run FastAPI backend
uvicorn main:app --reload
```

## Environment Variables
```
OPENAI_API_KEY=sk-...
```

## Included Plans (Initial Set)
- APWU Health Plan (71-004)
- FEP Blue Basic (71-005)
- FEP Blue Focus (71-017)
- FEP Blue Standard (71-005)
- Compass Rose Health Plan (71-028)
- GEHA Benefit Plan (71-006)
- GEHA Indemnity Benefit Plan (71-018)
- MHBP Consumer Option (71-016)
- MHBP Standard Option (71-007)
- SAMBA Health Benefit Plan (71-015)
