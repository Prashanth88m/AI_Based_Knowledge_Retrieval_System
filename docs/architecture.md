# System Architecture and Technology Stack

## 1. Introduction

The project, **Development of AI-Based Knowledge Retrieval Platform with Query Resolution System**, aims to develop a platform that allows users to retrieve relevant information from an uploaded knowledge base using natural-language queries.

The proposed system follows a Retrieval-Augmented Generation (RAG) approach. It combines document processing, semantic search, and AI-based response generation to provide answers grounded in the information available in the knowledge base.

A multi-agent architecture is proposed to divide query resolution into separate responsibilities, such as understanding user queries, retrieving relevant information, generating responses, requesting clarification, and maintaining conversation context.

This document describes the proposed system architecture, the responsibilities of its components, the information flow, the data models, and the technologies selected for the current prototype and future development.

## 2. Architecture Overview

The system is divided into the following major components:

1. User Interface and Knowledge Base Management
2. Backend and Application Logic
3. Document Upload and Processing
4. Knowledge Base Ingestion Pipeline
5. Embedding Generation and Semantic Search
6. AI Agent Layer
7. Multi-Agent Orchestrator
8. Response Generation and Citation
9. Voice Interaction
10. Query Analytics and Knowledge Base Management

The architecture supports two main workflows:

- **Document ingestion:** Processes uploaded documents and prepares their content for semantic retrieval.
- **Query resolution:** Understands a user's question, retrieves relevant information, and generates a response using the available knowledge base.

The current implementation includes document ingestion, deterministic query understanding (M2.1), thresholded semantic retrieval (M2.2), grounded response generation (M2.3), and a sequential orchestrator (M2.4). Interactive clarification, conversation memory, and voice interaction remain proposed extensions.

## 3. High-Level System Architecture

The following diagram illustrates the proposed architecture and the relationship between its major components.

```mermaid
flowchart TD
    U[User] --> UI[User Interface and Knowledge Base Management]

    subgraph ING["Document Ingestion Pipeline"]
        UI --> UP[Document Upload and Storage]
        UP --> EX[Document Processing and Text Extraction]
        EX --> CL[Data Cleaning and Chunking]
        CL --> EMB[Embedding Generation]
        EMB --> VS[Vector Storage and Semantic Search]
        DB[Document and Knowledge Base Metadata]
        UP --> DB
        CL --> DB
        VS --> DB
    end

    subgraph QUERY["Query Resolution Pipeline"]
        UI --> API[Backend and API Layer]
        API --> OR[Multi-Agent Orchestrator]

        OR --> QUA[Query Understanding Agent]
        OR <--> CMA[Conversation Memory Agent]
        OR --> CLA[Clarification Agent]
        OR --> RA[Retrieval Agent]
        QUA --> RA
        RA --> VS
        VS --> RA
        RA --> OR
        OR --> RGA[Response Generation Agent]
        RGA --> LLM[LLM / Foundation Model]
        LLM --> RC[Response and Citation Generation]
        RC --> CT[Confidence and Retrieval Transparency]
        CT --> UI
    end

    UI --> VOICE[Voice Input / Speech-to-Text]
    VOICE --> API
    UI --> TTS[Text-to-Speech / Voice Response]

    UI --> ANALYTICS[Query Analytics and Knowledge Gap Detection]
    ANALYTICS --> KBUPDATE[Knowledge Base Update Module]
    KBUPDATE --> UP
```

*The implemented path is query classification, retrieval, response generation, and structured response. Conversation memory, interactive clarification, voice, and analytics are still target-architecture components.*

## 4. Document Ingestion Workflow

The document ingestion workflow prepares uploaded files for semantic retrieval.

### 4.1 Document Upload

Users upload documents through the interface. The proposed system supports the following file formats:

- PDF
- DOCX
- TXT
- CSV

The upload component validates the file format before sending the document for processing.

### 4.2 Text Extraction

The document processing module extracts readable text from uploaded files.

Different extraction methods are used depending on the file format:

- PDF: Text extraction using `pypdf`.
- DOCX: Paragraph and table extraction using `python-docx`.
- TXT: Text decoding using Python.
- CSV: Row and column extraction using Python's built-in `csv` module.

### 4.3 Data Cleaning and Normalisation

Extracted text is cleaned before chunking. This includes removing unnecessary whitespace, normalising line breaks, and excluding empty lines.

### 4.4 Text Chunking

Large documents are divided into smaller text segments called chunks.

The current prototype uses character-based chunking with the following default settings:

| Parameter | Value |
|---|---:|
| Chunk size | 800 characters |
| Chunk overlap | 120 characters |
| Chunking method | Character-based |
| Boundary handling | Prefer word boundaries where possible |

Chunk overlap helps preserve context between neighbouring chunks and reduces the chance of losing information at segment boundaries.

### 4.5 Embedding Generation

Each text chunk is converted into a numerical vector using a sentence-transformer model.

The current prototype uses:

`sentence-transformers/all-MiniLM-L6-v2`

These embeddings represent the semantic meaning of the text and are used to compare documents with user queries.

### 4.6 Storage and Indexing

The current implementation stores chunk information and JSON-serialised embeddings in an SQLite database.

A custom Python cosine-similarity calculation is used to compare query embeddings with stored chunk embeddings.

The proposed architecture keeps the storage layer modular so that a dedicated vector database can be considered in a future version.

### Document Ingestion Data Flow

```mermaid
flowchart TD
    A[Upload Document] --> B[File Validation]
    B --> C[Text Extraction]
    C --> D[Text Cleaning]
    D --> E[Text Chunking]
    E --> F[Embedding Generation]
    F --> G[Store Chunks and Embeddings]
    G --> H[Semantic Retrieval Ready]
```

## 5. Query Resolution Workflow

The query resolution workflow handles questions submitted by users.

The target architecture describes five specialised agents coordinated by a Multi-Agent Orchestrator. M2.1-M2.4 implement the deterministic Query Understanding Agent, Retrieval Agent, Response Generation Agent, and the sequential orchestrator. Interactive Clarification and Conversation Memory Agents remain planned.

### 5.1 Query Understanding Agent

This agent receives the user's question before semantic retrieval. In M2.1, it uses deterministic, explainable standard-library rules rather than an LLM or external classifier.

Responsibilities:

- Classify clear queries as factual, procedural or comparative.
- Identify empty, generic, and unresolved short-reference queries as ambiguous.
- Return the original query, query type, classification confidence and routing decision.
- Record the matching rule as a human-readable explanation.
- Route clear queries to retrieval and stop ambiguous queries with a clarification-required result. An interactive Clarification Agent remains future work.

The classifier evaluates ambiguity first, followed by comparative, procedural and factual rules. For example, “How does supervised learning differ from unsupervised learning?” is comparative because the comparison rule takes precedence over procedural wording.

M2.1 result schema:

```json
{
  "original_query": "What is the difference between symmetric and asymmetric encryption?",
  "query_type": "comparative",
  "classification_confidence": 0.95,
  "routing_decision": "retrieve",
  "requires_clarification": false,
  "explanation": [
    "Matched comparative phrase: 'difference between'."
  ]
}
```

### 5.2 Retrieval Agent

M2.2 implements this agent as the component immediately after Query Understanding. It reuses the existing Sentence Transformer, SQLite storage and cosine-distance search implementation rather than introducing a second retrieval pipeline.

Responsibilities:

- Receive the Query Understanding routing outcome and skip search when clarification is required.
- Retrieve all candidate chunks through the existing semantic search function, then select configurable Top-K results.
- Convert lower-is-better cosine distance to a higher-is-better relevance score using `max(0, min(1, 1 - distance))`.
- Filter results below a configurable minimum relevance score.
- Detect exact duplicate chunk text, retain the closest match, and report its duplicate count.
- Return the original query, source document, chunk ID, text, cosine distance, relevance score and only genuinely available page or section metadata.
- Return explicit empty-knowledge-base and no-relevant-results outcomes.

Repeated upload was identified as the source of prior duplicate results: each ingestion generated new UUID rows for the same source and chunk index. No database-schema migration was needed. Re-ingestion now replaces existing chunks for that source, while the Retrieval Agent also deduplicates legacy duplicate rows at query time.

M2.2 retrieval result schema:

```json
{
  "original_query": "What is the CIA triad?",
  "source_document": "Cybersecurity Fundamentals.docx",
  "chunk_id": "stored-chunk-uuid",
  "retrieved_text": "The CIA Triad consists of...",
  "cosine_distance": 0.12,
  "relevance_score": 0.88,
  "chunk_index": 2,
  "duplicate_count": 1
}
```

`page` and `section` fields are omitted when the ingested data does not provide them. The current SQLite schema stores a chunk index but does not store document page or section information.

### 5.3 Response Generation Agent

`src/response_generation.py` implements the M2.3 Response Generation Agent. It receives the original query, the structured M2.1 classification, and the M2.2 retrieval results. Each passage retains its source filename, chunk ID, relevance score, chunk index, and any available page or section metadata.

Responsibilities:

- Build a provider prompt that permits answers only from the supplied passages, treats query and passage text as untrusted data, preserves qualifications, and requires an explicit insufficient-evidence response.
- Use a configurable OpenAI-compatible chat-completions provider when configured, without putting credentials in source, UI, or error messages.
- Use a clearly labelled extractive fallback when no provider key exists or a provider request fails. The fallback selects and organizes sentences from retrieved passages without adding factual content.
- Apply an evidence-vocabulary check to provider output; output that fails is replaced by the extractive fallback.
- Return citations constructed only from the retrieved results, never from model-generated source claims.
- Calculate and label evidence confidence using relevance and support coverage; explicitly distinguish it from guaranteed factual correctness.

The provider is optional; the application remains usable without external credentials or network calls to an LLM. The vocabulary check is a lexical safeguard, not a semantic entailment verifier.

#### Provider configuration and security

The provider reads configuration from the process environment:

| Variable | Purpose | Default |
|---|---|---|
| `NEXUS_LLM_API_KEY` | Provider credential; required to enable LLM requests | Unset (extractive fallback) |
| `NEXUS_LLM_PROVIDER` | Provider protocol | `openai_compatible` |
| `NEXUS_LLM_BASE_URL` | OpenAI-compatible API base URL | `https://api.openai.com/v1` |
| `NEXUS_LLM_MODEL` | Model identifier | `gpt-4o-mini` |
| `NEXUS_LLM_TIMEOUT_SECONDS` | Request timeout | `30` |

The HTTP integration uses Python's standard library and posts to `/chat/completions`. Credentials are sent only in the authorization header and are never included in the UI, serialized response, or error messages. If a provider key is configured, retrieved passages are sent to that provider; only use this with documents approved for that disclosure. Without a key, no provider request is made.

The system prompt treats the query and passage text as untrusted data and instructs the provider to answer only from retrieved evidence, preserve qualifications, and explicitly decline when evidence is insufficient. Every answer sentence must share at least 80% of its non-stopword terms with the retrieved context; unsupported negation markers are also rejected. Failing or empty output is replaced with sentences selected directly from retrieved passages. This lexical check can reject valid paraphrases and cannot detect every contradiction or prove entailment, so LLM answers are not guaranteed factual and should be reviewed for high-stakes use.

#### Evidence confidence

The displayed score is an application-level evidence-strength indicator, not an LLM self-rating, calibrated probability, or guarantee of factual correctness. Let `r̄` be the mean relevance score of the retrieved passages, `d` the number of distinct known source documents, and `n` the number of retrieved passages:

```text
support_factor = min(1.0, 0.70
                     + 0.10 * min(max(d - 1, 0), 2)
                     + 0.05 * min(n - 1, 4))
evidence_confidence = round(r̄ * support_factor, 3)
```

Scores below `0.45` are labelled low, below `0.75` moderate, and the remainder high. No passages produce zero confidence and an insufficient-evidence answer. Low-confidence answers are explicitly qualified in both the answer text and the interface.

### 5.4 Clarification Agent

This agent handles unclear, incomplete, or ambiguous user questions.

Responsibilities:

- Identify queries that require additional information.
- Request clarification from the user.
- Help refine the original query.
- Support another retrieval attempt when the initial results are insufficient.

### 5.5 Conversation Memory Agent

This agent manages relevant information from the ongoing conversation.

Responsibilities:

- Maintain useful conversation context.
- Provide relevant previous information for follow-up questions.
- Help interpret references to earlier messages.
- Supply contextual information to the Query Understanding Agent.

Conversation memory is part of the proposed architecture and is not currently implemented.

## 6. Multi-Agent Orchestration

`src/orchestrator.py` implements the M2.4 Multi-Agent Orchestrator and coordinates the implemented query workflow.

It is the central controller, not a separate sixth agent. It consumes the structured classification returned by the existing Retrieval Agent rather than reimplementing classification or starting a second retrieval pass.

### 6.1 Orchestration Process

1. The user submits a question and the current Top-K and relevance threshold.
2. The orchestrator calls the existing Retrieval Agent once. That agent runs the M2.1 classifier and returns its classification together with the M2.2 retrieval outcome.
3. If clarification is required, the workflow stops without semantic search or response generation.
4. If the knowledge base is empty or no passage meets the retrieval threshold, the workflow returns an explicit insufficient-evidence result and does not call the LLM.
5. Otherwise, the original query, classification and ranked passages are passed to the Response Generation Agent.
6. The generation agent uses the configured provider or its extractive fallback and attaches source attributions from those same passages.
7. The orchestrator returns classification, retrieval results, answer, confidence, generation mode, sources, processing status and sanitized error information when applicable.
8. The Streamlit Response Workspace presents the answer and citations; the Intelligence view continues to show classification and retrieval evidence.

### 6.2 Agent Orchestration Flow

```mermaid
flowchart TD
    U[User Query and Retrieval Settings] --> O[Multi-Agent Orchestrator]
    O --> R[Retrieval Agent]
    R --> Q[Query Understanding Agent]
    Q --> D{Clarification required?}
    D -->|Yes| O
    D -->|No| V[Existing Semantic Search]
    V --> R
    R -->|Ranked results| O
    O -->|Evidence available| G[Response Generation Agent]
    G -->|Configured| L[OpenAI-compatible LLM]
    G -->|No key or provider failure| F[Extractive fallback]
    L --> S[Evidence-grounded answer]
    F --> S
    S --> C[Retrieved-source citations and evidence confidence]
    O -->|No sufficient evidence| N[Insufficient-evidence result]
    C --> UI[Response Workspace]
    N --> UI
    O --> I[Intelligence view]
```

*The implemented orchestrator uses the Retrieval Agent's existing classification and retrieval response. LLM calls occur only when an API key is configured; no-result and clarification paths stop without an LLM call.*

## 7. Data Models

The system requires structured data models to represent uploaded documents, text chunks, embeddings, user queries, retrieval results, and generated responses.

The following schemas describe the proposed logical data structures. They are design-level representations and do not imply that all fields are currently stored in the prototype.

### 7.1 Document Schema

Represents an uploaded document.

```json
{
  "document_id": "doc_001",
  "filename": "sample_document.pdf",
  "file_type": "pdf",
  "upload_timestamp": "2026-11-15T10:30:00",
  "processing_status": "completed",
  "total_chunks": 12
}
```

### 7.2 Chunk Schema

Represents an individual text segment extracted from a document.

```json
{
  "chunk_id": "chunk_001",
  "document_id": "doc_001",
  "source": "sample_document.pdf",
  "chunk_index": 0,
  "content": "Example extracted document content...",
  "start_position": 0,
  "end_position": 800
}
```

### 7.3 Embedding Schema

Represents the numerical vector generated from a text chunk.

```json
{
  "embedding_id": "emb_001",
  "chunk_id": "chunk_001",
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "vector": [0.12, 0.34, 0.56]
}
```

*The vector values above are illustrative. The selected model produces 384-dimensional embeddings.*

### 7.4 Query Schema

Represents a question submitted by a user.

```json
{
  "query_id": "query_001",
  "user_query": "What is Retrieval-Augmented Generation?",
  "timestamp": "2026-11-15T10:35:00",
  "query_intent": "factual",
  "conversation_id": "conv_001"
}
```

### 7.5 Retrieval Result Schema

Represents information returned by the semantic retrieval process.

```json
{
  "result_id": "result_001",
  "query_id": "query_001",
  "chunk_id": "chunk_001",
  "source": "sample_document.pdf",
  "retrieved_content": "Relevant document passage...",
  "similarity_score": 0.82,
  "rank": 1
}
```

*The similarity score is illustrative. The current prototype displays cosine distance, calculated as 1 minus cosine similarity. A lower distance indicates a closer semantic match.*

### 7.6 Orchestration Response Schema

Represents the structured M2.4 result returned to the application. Retrieval result and source entries are derived from the existing M2.2 `RetrievalResult`; this response is not persisted in the SQLite database.

```json
{
  "original_query": "...",
  "query_classification": "factual",
  "query_understanding": {},
  "classification_confidence": 0.9,
  "retrieval_results": [],
  "retrieval_status": "no_relevant_results",
  "generated_answer": "The knowledge base does not contain enough relevant information to answer this query.",
  "answer_confidence": 0.0,
  "confidence_level": "low",
  "generation_mode": "none",
  "sources": [],
  "processing_status": "no_evidence",
  "message": "The knowledge base does not contain enough relevant information to answer this query.",
  "error_info": null
}
```

`generated_answer`, `answer_confidence`, and `sources` are null or empty when the query needs clarification or the workflow fails before generation. No-result queries return an explicit insufficient-evidence answer without calling the LLM.

## 8. Voice Interaction

The proposed system includes voice interaction using the Web Speech API.

Two capabilities are planned:

### 8.1 Speech-to-Text

The Speech Recognition interface of the Web Speech API can convert spoken questions into text.

The converted text can then be submitted to the normal query resolution pipeline.

### 8.2 Text-to-Speech

The Speech Synthesis interface of the Web Speech API can convert generated text responses into spoken output.

These features are intended to improve accessibility and provide an alternative way to interact with the platform.

Voice functionality is planned for a later development stage and is not part of the current prototype.

## 9. Supporting System Components

### 9.1 Document and Knowledge Base Metadata Database

Stores information about uploaded documents and their processing details, such as filenames, file types, chunk counts, and processing status.

### 9.2 Confidence and Retrieval Transparency

Provides information about the relevance of retrieved passages and their source documents.

The implemented Response Generation Agent exposes the confidence calculation described in Section 5.3. It measures evidence strength only; it is not calibrated to factual correctness.

### 9.3 Query Analytics and Knowledge Gap Detection

Collects query-related information to identify frequently asked questions, unsuccessful retrieval attempts, and topics that may be missing from the knowledge base.

### 9.4 Knowledge Base Update Module

Supports adding or updating documents in the knowledge base so that newly available information can be processed and made searchable.

These supporting components are included in the proposed architecture and are not currently implemented.

## 10. Technology Stack

The technology stack is divided into the tools used in the current prototype and technologies considered for future development.

| Component | Current Prototype | Proposed Development |
|---|---|---|
| Programming Language | Python 3.11 | Python |
| User Interface | Streamlit | Streamlit or an extended frontend |
| Document Extraction | pypdf, python-docx, csv module | Existing extraction modules |
| Text Processing | Custom Python chunking | Improved chunking pipeline |
| Embedding Model | all-MiniLM-L6-v2 | Sentence Transformers or suitable embedding model |
| Data Storage | SQLite | Modular database and vector storage |
| Embedding Storage | JSON-serialised vectors | Dedicated vector storage may be evaluated |
| Similarity Search | Custom cosine similarity | Optimised semantic search |
| Response Generation | OpenAI-compatible provider with extractive fallback | Additional provider integrations and stronger grounding evaluation |
| Agent Orchestration | Sequential M2.4 orchestrator | Interactive clarification, conversation memory and expanded agent workflows |
| Voice Interaction | Not implemented | Web Speech API |

### 10.1 Current Prototype Technologies

**Python 3.11:** Used as the main programming language for application logic, document processing, and retrieval.

**Streamlit:** Provides the current user interface for uploading documents, configuring retrieval, submitting queries, and viewing answers, confidence, citations and retrieved passages.

**Sentence Transformers:** Generates embeddings using the `all-MiniLM-L6-v2` model.

**SQLite:** Stores extracted chunks and their corresponding embeddings.

**Custom Cosine Similarity:** Compares query embeddings with stored embeddings and ranks the retrieved passages according to semantic distance.

### 10.2 Future Technology Options

Future development may evaluate additional LLM provider integrations, dedicated vector storage, interactive agent workflows, and Web Speech API integration.

The final selection of these technologies will depend on subsequent implementation and testing.

## 11. Architecture Decisions and Current Limitations

The current prototype uses a simple and modular architecture to establish the basic document ingestion and semantic retrieval workflow.

The following decisions and limitations have been identified:

1. **Streamlit interface:** Selected for the local document-management and query workspace.
2. **Sentence Transformer embeddings:** Selected to convert documents and user queries into semantic vectors.
3. **SQLite storage:** Used to store chunks and serialised embeddings without requiring a separate database service.
4. **Custom cosine similarity:** Used to rank retrieved chunks based on their semantic similarity to the query.
5. **Character-based chunking:** Used as a straightforward initial strategy with configurable chunk size and overlap.
6. **Optional LLM provider:** LLM response generation requires an explicitly configured environment key; without it the application uses an extractive fallback.
7. **Grounding limitations:** The prompt and evidence-vocabulary gate reduce unsupported output but do not prove semantic entailment or prevent every contradiction.
8. **Evidence confidence:** The application confidence is a deterministic evidence-strength heuristic, not a calibrated probability of factual correctness.
9. **Partially implemented agent layer:** Query Understanding, Retrieval, Response Generation and sequential Orchestration are implemented; interactive clarification and memory remain planned.
10. **No conversation memory:** Follow-up context management has not yet been developed.
11. **No voice interaction:** Web Speech API integration remains a planned feature.
12. **Limited retrieval evaluation:** The current evaluation uses a small sample knowledge base and a limited set of manually prepared queries.

These limitations provide direction for the next stages of development.

## 12. Milestone 1 Requirement Mapping

| Milestone Requirement | Architecture Coverage |
|---|---|
| Study RAG architecture | Sections 1, 2 and 4 |
| Understand multi-agent query resolution | Sections 5 and 6 |
| Study embeddings, chunking and vector search | Sections 4 and 10 |
| Study Web Speech API | Section 8 |
| Design overall system architecture | Section 3 |
| Define five agent responsibilities | Section 5 |
| Design orchestration and information flow | Section 6 |
| Define document and chunk schemas | Section 7 |
| Define embedding and query schemas | Section 7 |
| Define retrieval result and response schemas | Section 7 |

## 13. Conclusion

The proposed architecture establishes the foundation for an AI-based knowledge retrieval platform using RAG and multi-agent query resolution.

The current prototype demonstrates the initial document ingestion process, embedding generation, storage, and semantic retrieval across multiple document formats.

Milestones 2.1-2.4 now provide deterministic query understanding, thresholded retrieval, an optional LLM-backed response generation agent with an extractive fallback, and sequential orchestration. Interactive clarification, conversation memory, voice interaction, and broader knowledge-base analytics remain future extensions.

These design decisions provide a structured direction for the remaining development milestones.
