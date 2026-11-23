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

The current implementation focuses on the document ingestion and semantic retrieval stages. The remaining components form the proposed target architecture for subsequent development.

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
        RA --> VS
        VS --> RA
        RA --> RGA[Response Generation Agent]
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

*Note: This is the proposed target architecture. Some components are conceptual and have not yet been implemented in the current prototype.*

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

The target workflow uses five specialised agents coordinated by a Multi-Agent Orchestrator. M2.1 implements the Query Understanding Agent as a deterministic pre-retrieval component; the remaining agents are planned.

### 5.1 Query Understanding Agent

This agent receives the user's question before semantic retrieval. In M2.1, it uses deterministic, explainable standard-library rules rather than an LLM or external classifier.

Responsibilities:

- Classify clear queries as factual, procedural or comparative.
- Identify empty, generic, and unresolved short-reference queries as ambiguous.
- Return the original query, query type, classification confidence and routing decision.
- Record the matching rule as a human-readable explanation.
- Route clear queries to the existing Retrieval Agent and ambiguous queries to the future Clarification Agent.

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

This agent uses the retrieved information to prepare a natural-language response.

Responsibilities:

- Receive relevant passages from the Retrieval Agent.
- Use retrieved information as context for response generation.
- Generate answers grounded in the available knowledge base.
- Support source references in the generated response.
- Avoid presenting unsupported information as verified knowledge.

The proposed implementation uses an LLM or foundation model for response generation. This functionality is not yet implemented in the current retrieval prototype.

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

The Multi-Agent Orchestrator coordinates the five agents and manages the order in which they perform their tasks.

It acts as the central controller of the query resolution process. It is not considered a separate sixth agent.

### 6.1 Orchestration Process

1. The user submits a question through the interface.
2. The Conversation Memory Agent provides relevant context when available.
3. The Query Understanding Agent analyses the question.
4. The Query Understanding Agent returns an explicit routing decision.
5. If the question is unclear, it is flagged for the future Clarification Agent.
6. Once the query is sufficiently clear, the implemented Retrieval Agent searches the knowledge base, filters low-relevance passages and returns structured results.
7. Retrieved passages and source information are passed to the Response Generation Agent.
8. The Response Generation Agent prepares a grounded response using the retrieved information.
9. The response and available source references are passed to the response interface.
10. Relevant conversation context may be maintained for future follow-up questions.

### 6.2 Agent Orchestration Flow

```mermaid
flowchart TD
    U[User Submits Query] --> O[Multi-Agent Orchestrator]

    O --> M[Conversation Memory Agent]
    M --> Q[Query Understanding Agent]

    Q --> D{Is Clarification Required?}

    D -->|Yes| C[Clarification Agent]
    C --> U

    D -->|No| R[Retrieval Agent]
    R --> V[Semantic Search and Knowledge Base]
    V --> R

    R --> G[Response Generation Agent]
    G --> L[LLM / Foundation Model]
    L --> S[Response and Citation Generation]
    S --> T[Confidence and Retrieval Transparency]
    T --> UI[Display Response to User]
```

*This diagram represents the proposed orchestration flow, not an implemented multi-agent execution pipeline.*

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

### 7.6 Response Schema

Represents the response prepared for the user.

```json
{
  "response_id": "response_001",
  "query_id": "query_001",
  "answer": "Retrieval-Augmented Generation combines retrieval with response generation...",
  "source_references": [
    "sample_document.pdf"
  ],
  "confidence_status": "to_be_evaluated",
  "timestamp": "2026-11-15T10:36:00"
}
```

*This is a proposed response structure. The current prototype returns retrieved passages rather than generating final natural-language answers.*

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

The proposed component can help users understand which knowledge-base content supports a response. A formal confidence threshold or calibrated confidence score has not yet been implemented.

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
| Response Generation | Not implemented | LLM / Foundation Model |
| Agent Orchestration | Not implemented | Multi-Agent Orchestrator |
| Voice Interaction | Not implemented | Web Speech API |

### 10.1 Current Prototype Technologies

**Python 3.11:** Used as the main programming language for application logic, document processing, and retrieval.

**Streamlit:** Provides the current user interface for uploading documents, configuring chunking, submitting queries, and viewing retrieved passages.

**Sentence Transformers:** Generates embeddings using the `all-MiniLM-L6-v2` model.

**SQLite:** Stores extracted chunks and their corresponding embeddings.

**Custom Cosine Similarity:** Compares query embeddings with stored embeddings and ranks the retrieved passages according to semantic distance.

### 10.2 Proposed Technologies

Future development may introduce an LLM-based response generation component, multi-agent orchestration, dedicated vector storage, and Web Speech API integration.

The final selection of these technologies will depend on subsequent implementation and testing.

## 11. Architecture Decisions and Current Limitations

The current prototype uses a simple and modular architecture to establish the basic document ingestion and semantic retrieval workflow.

The following decisions and limitations have been identified:

1. **Streamlit interface:** Selected to develop and test the initial application quickly.
2. **Sentence Transformer embeddings:** Selected to convert documents and user queries into semantic vectors.
3. **SQLite storage:** Used to store chunks and serialised embeddings without requiring a separate database service.
4. **Custom cosine similarity:** Used to rank retrieved chunks based on their semantic similarity to the query.
5. **Character-based chunking:** Used as a straightforward initial strategy with configurable chunk size and overlap.
6. **No LLM response generation:** The current application retrieves relevant passages but does not generate complete AI-based answers.
7. **Partially implemented agent layer:** Query Understanding and Retrieval are implemented; clarification, response generation and memory remain planned.
8. **No conversation memory:** Follow-up context management has not yet been developed.
9. **No voice interaction:** Web Speech API integration remains a planned feature.
10. **Limited retrieval evaluation:** The current evaluation uses a small sample knowledge base and a limited set of manually prepared queries.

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

The proposed architecture extends this foundation with specialised agents, orchestration, LLM-based response generation, conversation memory, voice interaction, and supporting knowledge-base management components.

These design decisions provide a structured direction for the remaining development milestones.
