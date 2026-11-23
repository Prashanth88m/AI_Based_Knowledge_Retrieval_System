# AI-Based Knowledge Retrieval Platform

An AI-based knowledge retrieval platform that allows users to upload documents, process their content, generate semantic embeddings and retrieve relevant information using natural language queries. Milestone 2.1 adds deterministic query understanding, and Milestone 2.2 adds a modular Retrieval Agent.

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

## 3. System Workflow

1. **Document Upload:** Users upload PDF, DOCX, TXT or CSV files.
2. **Text Extraction:** The application extracts text from the uploaded documents.
3. **Text Cleaning:** Extracted content is normalized by removing unnecessary whitespace.
4. **Chunking:** The text is divided into smaller overlapping sections.
5. **Embedding Generation:** Sentence Transformers converts each chunk into a numerical embedding.
6. **Storage:** Document chunks, source information and serialized embeddings are stored in SQLite.
7. **Query Understanding:** A deterministic standard-library classifier identifies factual, procedural, comparative or ambiguous intent. It returns an explainable confidence score and routing decision.
8. **Retrieval Agent:** Clear queries are passed to a modular agent that reuses semantic search, removes exact duplicate chunks, converts cosine distance to a relevance score (`1 - distance`), applies the configured threshold and selects Top-K results. Ambiguous queries are not retrieved until refined.
9. **Result Display:** The application displays query classification, relevance score, cosine distance, chunk ID and genuinely available metadata for each retrieved passage.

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

**Step 5: Run the application**

```powershell
streamlit run app.py
```

The application will open in your browser. On the first run, Sentence Transformers downloads the embedding model, which may take some time.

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
│   ├── text_chunker.py
│   └── vector_store.py
│
└── docs/
    ├── architecture.md
    ├── milestone1_plan.md
    ├── research_and_technical_understanding.md
    └── retrieval_evaluation.md
```

The SQLite database is generated locally when the application runs and is excluded from the Git repository.

## 6. Current Implementation Limitations

This repository contains document ingestion, deterministic query understanding and thresholded semantic retrieval.

The following capabilities are planned for subsequent development:

- LLM-based response generation using Gemini or another suitable language model.
- Multi-agent orchestration beyond the implemented Query Understanding and Retrieval Agents.
- Interactive query clarification; M2.1 currently flags ambiguous queries only.
- Conversation memory.
- Source citation generation in natural-language responses.
- Voice input and output using the Web Speech API.

The five proposed agents and their responsibilities are documented in the system architecture. They are not yet implemented in the current prototype.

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
