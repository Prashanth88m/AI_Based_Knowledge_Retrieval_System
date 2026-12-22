# NEXUS — AI-Based Knowledge Retrieval System
## Final Project Report (Infosys Springboard Virtual Internship)

### 1. Problem Statement & Objectives
Static document search struggles with semantic meaning, multi-turn follow-ups, ambiguous requests, and hallucinated LLM answers. **NEXUS** solves this with a grounded multi-agent Retrieval-Augmented Generation (RAG) platform supporting:
- Multi-format document ingestion (`PDF`, `DOCX`, `TXT`, `CSV`) with chunk metadata and vector indexing.
- Sequential multi-agent query resolution (Query Understanding, Clarification, Conversation Memory, Retrieval, Response Generation).
- Browser-based voice interaction (Web Speech API STT & TTS).
- Evidence-level transparency (citations, chunk IDs, relevance scores, confidence indicator, abstention).
- Separate query analytics and knowledge gap detection (`analytics.db`).

### 2. System Architecture & Tech Stack
- **Frontend:** React + Vite (`frontend/`), Lucide React icons, Web Speech API (`SpeechRecognition` + `speechSynthesis`), responsive dark-mode SaaS UI with animated `NexusBotHero`, prompt pills, live retrieval telemetry bar, transparency drawer, and M4.1 Analytics dashboard.
- **Backend API:** FastAPI (`api.py`), Uvicorn, Pydantic, CORS configured for local dev and Vercel deployments.
- **Ingestion & Indexing:** `pypdf`, `python-docx`, `csv`, text normalization, chunking (`chunk_size=800`, `chunk_overlap=120`), embeddings via `sentence-transformers/all-MiniLM-L6-v2` stored in SQLite (`knowledge_base.db`).
- **Multi-Agent Layer (`src/`):**
  - `query_understanding.py` — classifies queries (`factual`, `procedural`, `comparative`, `ambiguous`) with confidence & routing.
  - `clarification_agent.py` — flags ambiguous/incomplete/multi-part requests and produces targeted follow-up prompts.
  - `conversation_memory_agent.py` — maintains bounded multi-turn context (`last 8 messages`) separate from permanent KB storage.
  - `retrieval_agent.py` — semantic search, Top-K ranking (`1/3/5/8`), configurable `min_relevance_score` (`0.20–0.40`).
  - `response_generation.py` — grounded Groq LLM synthesis (`openai/gpt-oss-20b`) with vocabulary grounding check and deterministic extractive fallback.
  - `orchestrator.py` — sequential pipeline coordination with structured dataclasses and error handling.
- **Analytics & Gap Detection:** Dedicated SQLite database (`analytics.db`, separate from `knowledge_base.db`) tracking query type, referenced domain, confidence, unanswered/low-confidence queries, clarifications, recurring themes, daily confidence trend, and multi-axis filtering.
- **Legacy Prototype:** Streamlit (`app.py`).

### 3. API Endpoints
- `GET /` & `GET /health` — service status and active `analytics_db`.
- `POST /chat` — runs full multi-agent RAG pipeline and logs analytics.
- `GET /documents` — lists indexed sources and chunk counts.
- `POST /documents/upload` (multi-file) & `POST /upload` (legacy single-file) — extracts, chunks, embeds, and indexes `.pdf`, `.docx`, `.txt`, `.csv`.
- `DELETE /documents/{source_name}` & `DELETE /documents` — removes one document or clears the KB.
- `GET /analytics` — returns KPI summary, detected knowledge gaps, recurring themes, daily confidence trend, top domains, and recent query log (filterable by `domain`, `query_type`, `confidence_level`, `status`, `days`).

### 4. Testing & Evaluation Across 4 Domains
Tested on **4 distinct held-out knowledge domains** (exceeding M4's 3-domain requirement), covering 43 queries (18 manually annotated, 25 programmatic):
1. `urban_tree_canopy_guide.pdf` (PDF — urban forestry)
2. `community_water_plan.docx` (DOCX — rainwater & greywater management)
3. `observatory_operations.txt` (TXT — telescope observatory SOP)
4. `regional_transit_metrics.csv` (CSV — Harbor Ferry & Hill Shuttle KPIs)

- **Unit & Integration Tests (`pytest tests`):** **113 passed, 4 failed** across 11 test modules covering ingestion, vector store, query understanding, retrieval, clarification, conversation memory, response generation, orchestrator, evaluation framework, and app integration (run against `tests/` so the standalone root `test_groq.py` script is not collected). The 4 failures occur in `tests/test_answer_generation_integration.py` due to paragraph-level chunk splitting shifting hardcoded chunk indices and separating short intro lines from following details (detailed in Section 6).
- **Ingestion & Chunking Fidelity:** Headings **24/24 (100%)**, Heading Order **20/20 (100%)**, Text Spans **8/8 (100%)**, Relationships **5/5 (100%)**, Chunk Spans **7/7 (100%)**.

### 5. Optimization Results (Before `phase2_3` vs After `phase4`)
Configuration: `all-MiniLM-L6-v2`, `top_k=3`, `min_relevance_score=0.3`, `chunk_size=800`, `chunk_overlap=120`.
- **Reference-claim completeness:** `53.9%` → **`59.8%` (+5.9 pp)**
- **Unsupported-sentence rate (lexical proxy):** `18.0%` → **`14.3%` (−3.7 pp)**
- **Answer-sentence evidence support (lexical proxy):** `82.0%` → **`85.7%` (+3.7 pp)**
- **Answer relevance (lexical proxy):** `37.9%` → `34.2%` (−3.7 pp)
- **Insufficient-evidence abstention accuracy:** **`100.0%`** (maintained)
- **Follow-up resolution & context retention:** **`100.0%`** (maintained)
- **Recall@K / MRR / Evidence coverage:** `77.4%` / `69.9%` / `79.8%` (maintained)
- **Citation precision / recall:** `53.6%` / `61.9%` (maintained)
- **Repetition rate:** **`0.0%`** (maintained)
- **Reliability & UI Fixes:**
  - Fixed `UnboundLocalError` in `src/retrieval_agent.py` by moving `candidates = search_function(...)` outside the `if search_function is None:` branch and removing noisy debug printing.
  - Added an `isinstance(candidate, str)` guard before `_has_evidence_vocabulary()` in `src/response_generation.py`.
  - Aligned `src/analytics.py` status tracking (`clarification_required`, `no_evidence`) and excluded error/clarification rows from knowledge-gap counts.
  - Updated React UI (`frontend/src/App.jsx` & `App.css`) to render `moderate` confidence in amber, surface `Top relevance` beside `Confidence`, and preserve the backend's strict `low_confidence` safeguard when extractive evidence selection is unavailable.

### 6. Limitations & Future Work
- **Paragraph-Level Chunk Splitting:** `src/text_chunker.py` splits individual headings and short paragraphs into separate chunks (~90 chars average on the pre-indexed `.txt`/`.docx` fixtures), which caused the 4 failures in `tests/test_answer_generation_integration.py` (shifted chunk indices and separated intro sentences from their following details). Merging short headings/lead-in lines with adjacent body text is planned.
- **Generic Section-Summary Retrieval:** Short queries like *"Summarize the 'Purpose' section"* scored low/missed in pure dense retrieval; hybrid BM25 + section-title boosting and query expansion will improve summary recall.
- **Cross-Document Synthesis:** Multi-document queries (e.g., combining tree care + rainwater irrigation) require multi-hop retrieval beyond a single Top-3 pass.
- **LLM Rate Limits & Hosting Memory:** Groq's `on_demand` tier caps `openai/gpt-oss-20b` at 10 RPM (`429`), handled via automatic extractive fallback (also exercised during the Phase 4 evaluation run). Hosting `sentence-transformers` + PyTorch requires >512 MB RAM (recommended: Railway / higher-RAM container or API-based embeddings).
- **Browser Voice Support:** Web Speech API works best in Chrome/Edge; unsupported browsers degrade gracefully with inline error banners.
- **Future Enhancements:** Hybrid vector + keyword search (RRF), persistent multi-user auth, streaming token responses, and automated gap-driven document recommendations.