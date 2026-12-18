# AI-Based Knowledge Retrieval Platform

An AI-based knowledge retrieval platform that allows users to upload documents, process their content, generate semantic embeddings, retrieve relevant information and prepare grounded answers using natural-language queries. Milestones 2.1-2.4 provide deterministic query understanding, semantic retrieval, response generation and sequential agent orchestration; Milestone 3 adds query clarification, per-conversation memory, browser voice interaction and expandable response evidence.

## 1. Current Features

- Upload PDF, DOCX, TXT and CSV documents.
- Extract and normalize text from supported formats.
- Split extracted text into overlapping chunks.
- Generate semantic embeddings using Sentence Transformers.
- Store document chunks and serialized embeddings in SQLite.
- Perform semantic similarity search using custom Python cosine similarity.
- Retrieve and display the most relevant passages with source filenames and similarity distances.
- Configure chunk size, overlap and the number of retrieved results.
- Classify clear queries as factual, procedural or comparative before retrieval.
- Flag ambiguous queries for a future clarification workflow, with an explainable routing decision and confidence score.
- Route clear queries through the Retrieval Agent, which applies configurable Top-K and relevance-score filtering.
- Return structured retrieval results with source, chunk ID, cosine distance, relevance score and available metadata.
- Deduplicate exact retrieved text and replace previous chunks when a source file is re-ingested.
- Generate answers from retrieved evidence using a configurable OpenAI-compatible provider, with an extractive fallback when no provider is configured or a provider request fails.
- Attribute each answer to the actual retrieved document, chunk, relevance score and available metadata.
- Show an evidence-strength confidence indicator that is explicitly not a guarantee of factual correctness.
- Orchestrate query classification, retrieval and response generation, including clarification, no-evidence and low-confidence outcomes.
- Ask targeted follow-up questions for selected ambiguous, incomplete or multi-part queries, then route the refined query through the existing pipeline.
- Keep bounded, relevant conversation context within each conversation without adding it to the permanent knowledge base or treating it as answer evidence.
- Use browser speech recognition to review a transcription before submission, and optionally read generated answers aloud with playback controls.
- Inspect expandable, citation-linked evidence passages with source metadata, relevance scores and confidence information.
- Navigate a responsive NEXUS dashboard for knowledge search, library management, retrieval intelligence, response-workspace staging and local retrieval settings.
- Review indexed document and chunk counts, inspect retrieved passages, and clear the local index after confirmation.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| User Interface | Streamlit |
| PDF Extraction | pypdf |
| DOCX Extraction | python-docx |
| CSV Processing | Python built-in csv module |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Data Storage | SQLite |
| Embedding Storage | JSON-serialized vectors |
| Similarity Search | Custom Python cosine similarity |
| LLM Provider | Configurable OpenAI-compatible chat-completions API (Python standard library) |
| No-provider response mode | Extractive answer assembled from retrieved sentences |

## 3. System Workflow

1. **Document Upload:** Users upload PDF, DOCX, TXT or CSV files.
2. **Text Extraction:** The application extracts text from the uploaded documents.
3. **Text Cleaning:** Extracted content is normalized by removing unnecessary whitespace.
4. **Chunking:** The text is divided into smaller overlapping sections.
5. **Embedding Generation:** Sentence Transformers converts each chunk into a numerical embedding.
6. **Storage:** Document chunks, source information and serialized embeddings are stored in SQLite.
7. **Clarification and query understanding:** The M3 clarification agent asks targeted questions for selected ambiguous or multi-part requests. After the user's response, the refined query is classified by the existing deterministic M2.1 classifier.
8. **Conversation memory and retrieval:** Relevant, bounded context from the current conversation helps resolve follow-ups. The existing semantic search removes exact duplicate chunks, converts cosine distance to a relevance score (`1 - distance`), applies the configured threshold and selects Top-K results; conversation memory is not stored in the knowledge base or used as source evidence.
9. **Response generation:** The M2.3 agent grounds its answer in retrieved passages using a configured provider, or selects and organizes sentences from those passages when using the extractive fallback.
10. **Transparency and voice:** The interface displays the answer, generation mode, evidence confidence and citations linked to expandable retrieved passages. Supported browsers can transcribe a query for review before submission and read the generated answer aloud.

## 4. Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Internet connection for the initial embedding model download

### Windows Setup

**Step 1: Clone the repository**

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI_Based_Knowledge_Retrieval_System
```

**Step 2: Create a virtual environment**

```powershell
py -3.11 -m venv .venv
```

**Step 3: Activate the virtual environment**

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the following command in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

**Step 4: Install dependencies**

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Step 5: (Optional) Configure an OpenAI-compatible LLM provider**

Without an API key, the application uses its clearly labelled extractive fallback and makes no LLM request. To configure a provider in PowerShell, set the key only in the current terminal session and do not commit it:

```powershell
$secret = Read-Host "LLM API key" -AsSecureString
$env:NEXUS_LLM_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
$env:NEXUS_LLM_PROVIDER = "openai_compatible"
$env:NEXUS_LLM_BASE_URL = "https://api.openai.com/v1"
$env:NEXUS_LLM_MODEL = "gpt-4o-mini"
$env:NEXUS_LLM_TIMEOUT_SECONDS = "30"
```

The provider, endpoint, model, and timeout are configurable through `NEXUS_LLM_PROVIDER`, `NEXUS_LLM_BASE_URL`, `NEXUS_LLM_MODEL`, and `NEXUS_LLM_TIMEOUT_SECONDS`. The default provider integration uses the OpenAI-compatible `/chat/completions` API. The key is read from `NEXUS_LLM_API_KEY`; it is not shown in the UI or included in errors. Do not configure a remote provider for confidential documents unless their disclosure to that provider is approved.

**Step 6: Run the application**

```powershell
streamlit run app.py
```

The application will open in your browser. On first use, Sentence Transformers may need to download the embedding model.

## 5. Project Structure

```text
AI_Based_Knowledge_Retrieval_System/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── orchestrator.py
│   ├── query_understanding.py
│   ├── response_generation.py
│   ├── retrieval_agent.py
│   ├── text_chunker.py
│   └── vector_store.py
│
├── tests/
│   ├── test_app.py
│   ├── test_orchestrator.py
│   ├── test_query_understanding.py
│   ├── test_response_generation.py
│   ├── test_retrieval_agent.py
│   └── test_vector_store_management.py
│
└── docs/
    ├── architecture.md
    ├── milestone1_plan.md
    ├── research_and_technical_understanding.md
    └── retrieval_evaluation.md
```

The SQLite database is generated locally when the application runs and is excluded from the Git repository.

## 6. Current Implementation Limitations

Clarification decisions use deterministic heuristics and may not recognize every ambiguous request. Conversation memory is session-local and bounded; it is not durable across sessions. Voice features depend on browser support, microphone permissions and a secure browser context (HTTPS or localhost). The provider grounding prompt and an evidence-vocabulary check reduce unsupported output, but cannot prove semantic entailment; review generated answers and source passages for high-stakes use.

## 7. Evaluation

The retrieval pipeline was manually evaluated using sample documents from four knowledge domains:

- Artificial Intelligence and Retrieval-Augmented Generation
- Cybersecurity
- Machine Learning
- Data Analytics

A total of 14 test queries were used to examine factual, conceptual, comparative, procedural and unavailable-information retrieval scenarios.

Detailed test results, observations and limitations are available in:

`docs/retrieval_evaluation.md`

## 8. Documentation

Additional project documentation:

- `docs/architecture.md` – Proposed system architecture, agent responsibilities, orchestration flow and data models.
- `docs/milestone1_plan.md` – Milestone 1 objectives and implementation plan.
- `docs/research_and_technical_understanding.md` – Research on RAG, embeddings, chunking, semantic search, multi-agent systems and Web Speech API.
- `docs/retrieval_evaluation.md` – Manual retrieval evaluation and findings.

## 9. Security and Repository Guidelines

- Do not upload confidential, personal or restricted documents.
- Local databases, virtual environments and generated cache files should remain excluded from Git.
- Do not commit API keys, credentials or environment secrets.
- Use suitable permissions and access controls when handling private knowledge-base documents.
