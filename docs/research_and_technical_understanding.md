# Research and Technical Understanding

## 1. Introduction

This document presents the technical concepts studied during the development of the **AI-Based Knowledge Retrieval Platform with Query Resolution System**.

The research focuses on Retrieval-Augmented Generation (RAG), document processing, text embeddings, semantic similarity, vector search, multi-agent query resolution, and voice interaction using the Web Speech API.

The purpose of this study is to understand the technologies and approaches required to build a knowledge retrieval platform that can process uploaded documents, understand natural-language questions, retrieve relevant information, and provide meaningful responses.

The findings from this research are used to guide the system architecture and technology decisions for the project.

## 2. Retrieval-Augmented Generation (RAG)

### 2.1 What is RAG?

Retrieval-Augmented Generation (RAG) is an approach that combines information retrieval with the text-generation capabilities of a Large Language Model (LLM).

A traditional language model generates responses based primarily on the information learned during its training. However, this information may not include private documents, organisation-specific knowledge, or recently updated information.

RAG addresses this limitation by retrieving relevant information from an external knowledge source and providing it as context to the language model before generating a response.

This allows the generated response to be based on information available in the supplied knowledge base.

### 2.2 Main Stages of RAG

A basic RAG pipeline consists of three major stages:

**1. Retrieval**

When a user submits a question, the system searches the knowledge base to identify document passages that are semantically related to the query.

**2. Augmentation**

The retrieved passages are combined with the original user question to provide additional context to the language model.

**3. Generation**

The language model uses the question and retrieved context to generate a natural-language response.

### 2.3 End-to-End RAG Pipeline

The complete RAG workflow involves two major processes.

**A. Document Indexing Process**

1. Upload documents into the system.
2. Extract text from the uploaded files.
3. Clean and normalise the extracted content.
4. Divide the content into smaller chunks.
5. Generate embeddings for each chunk.
6. Store the chunks, embeddings, and associated metadata.

**B. Query Processing Process**

1. Receive a natural-language question from the user.
2. Generate an embedding for the question.
3. Search the knowledge base for semantically similar chunks.
4. Retrieve the most relevant passages.
5. Provide the retrieved passages as context to the language model.
6. Generate a response based on the retrieved information.
7. Present the response and its source references to the user.

### 2.4 Importance of RAG in This Project

RAG is the foundation of the proposed knowledge retrieval platform.

It allows users to ask questions about uploaded documents without manually searching through every file.

For example, a user may upload cybersecurity documentation and ask:

*What are the three principles of the CIA Triad?*

The system can retrieve the relevant passage from the uploaded document and use that information to prepare an answer.

The current prototype implements document ingestion and semantic retrieval. LLM-based response generation is planned for a later development stage.

## 3. Embeddings and Semantic Search

### 3.1 What are Embeddings?

Embeddings are numerical representations of text, images, or other information.

In text-based retrieval systems, an embedding model converts a sentence or document passage into a numerical vector that represents its semantic meaning.

Texts with similar meanings can have similar vector representations, even when they use different words.

For example:

- "How does machine learning work?"
- "Explain the working of ML."

Although the wording is different, both questions express a similar meaning.

An embedding model helps represent this semantic relationship numerically.

### 3.2 Embedding Model Used in the Project

The current prototype uses:

`sentence-transformers/all-MiniLM-L6-v2`

This model converts text into 384-dimensional embedding vectors.

The same embedding model is used for document chunks and user queries so that their vectors can be compared in the same embedding space.

### 3.3 Semantic Similarity

Semantic similarity measures how closely two pieces of text are related in meaning.

In the current prototype, cosine similarity is used to compare the query embedding with stored document embeddings.

Cosine similarity can be represented as:

\[
\text{Similarity}(A,B)=
\frac{A \cdot B}{\|A\|\|B\|}
\]

Where:

- A represents the query embedding.
- B represents a document-chunk embedding.
- The dot product measures the relationship between the vectors.
- The vector magnitudes are used for normalisation.

The current implementation converts similarity into cosine distance:

\[
\text{Distance}=1-\text{Similarity}
\]

A lower cosine distance indicates greater similarity between the query and the retrieved passage.

The results are ranked in ascending order of cosine distance.

### 3.4 Importance of Semantic Search

Traditional keyword search mainly looks for matching words or phrases.

Semantic search focuses on the meaning of the query and the content being searched.

For example, a search for "ways to protect a computer network" may retrieve a passage discussing network security measures even if the exact phrase does not appear in the document.

This makes semantic search useful when users ask questions in different ways.

## 4. Document Chunking Strategies

### 4.1 What is Chunking?

Chunking is the process of dividing a large document into smaller sections called chunks.

Instead of converting an entire document into a single embedding, the system divides the document into manageable text segments and generates an embedding for each segment.

This allows the retrieval system to identify specific passages related to a user's question.

### 4.2 Importance of Chunking

Chunking is important because:

- Large documents may contain multiple unrelated topics.
- Smaller sections make it easier to identify relevant information.
- Individual chunks can be retrieved instead of processing the entire document.
- Appropriate chunk sizes help preserve useful context.
- Chunking supports efficient embedding generation and retrieval.

### 4.3 Common Chunking Approaches

**1. Fixed-Size Chunking**

The document is divided into sections containing a predefined number of characters or tokens.

It is simple to implement and provides control over chunk size.

However, it may divide sentences or paragraphs at inconvenient positions.

**2. Sentence-Based Chunking**

The document is divided according to sentence boundaries.

This helps preserve complete sentences, but chunk lengths may vary.

**3. Paragraph-Based Chunking**

The document is divided according to paragraph boundaries.

This can preserve the original organisation of the document, although paragraph sizes may differ significantly.

**4. Recursive Chunking**

The document is divided using a sequence of separators, such as headings, paragraphs, sentences, and smaller text boundaries.

The method attempts to preserve larger meaningful sections before splitting them into smaller parts.

### 4.4 Chunk Overlap

Chunk overlap refers to the amount of text shared between neighbouring chunks.

For example, when a document is divided into chunks of 800 characters with an overlap of 120 characters, part of one chunk is repeated at the beginning of the next chunk.

Overlap helps preserve contextual information when an important explanation spans a chunk boundary.

However, excessive overlap can increase the number of chunks, storage requirements, and repeated retrieval results.

### 4.5 Chunking Strategy Selected for the Project

The current prototype uses custom character-based chunking.

The initial configuration is:

| Parameter | Selected Value |
|---|---:|
| Chunk size | 800 characters |
| Chunk overlap | 120 characters |
| Strategy | Character-based |
| Boundary handling | Prefer word boundaries where possible |

These values are used as an initial experimental baseline.

Retrieval evaluation can help determine whether different chunk sizes or overlap values improve the quality of retrieved passages.

The selected values are not considered universally optimal.

## 5. Vector Search and Knowledge Storage

### 5.1 What is Vector Search?

Vector search is a retrieval technique that searches for information by comparing numerical vector representations.

In a RAG system, document chunks and user queries are converted into embeddings.

The system compares the query vector with stored document vectors and identifies the closest matches.

The closest matches are returned as potentially relevant passages.

### 5.2 Vector Databases

A vector database is a storage system designed to store, organise, and retrieve vector embeddings efficiently.

It supports similarity-search operations and can maintain additional metadata associated with each vector.

Vector databases are commonly used in RAG applications because they help retrieve relevant document chunks from large collections of information.

### 5.3 Metadata in Retrieval Systems

Along with embeddings, retrieval systems may store metadata such as:

- Document filename.
- Document identifier.
- Chunk identifier.
- Chunk index.
- Original text content.
- Page or section information, where available.

Metadata helps identify the source of retrieved information and supports document management and citation generation.

### 5.4 Storage Approach Used in the Current Prototype

The current implementation uses SQLite to store document chunks and JSON-serialised embeddings.

A custom Python cosine-similarity function compares query embeddings with the stored embeddings.

This approach establishes the basic semantic retrieval workflow without requiring a separate vector database service.

A dedicated vector database can be evaluated as a future improvement if the size of the knowledge base or retrieval requirements increase.

## 6. Multi-Agent Query Resolution

### 6.1 Introduction to Multi-Agent Systems

A multi-agent system is an approach in which multiple specialised agents work together to complete a larger task.

Each agent is assigned a particular responsibility and communicates with other components to contribute to the overall workflow.

In an AI-based query resolution system, different agents can handle query understanding, information retrieval, response generation, clarification, and conversation context.

Dividing these responsibilities helps organise the system into smaller logical components.

### 6.2 Why Use Multiple Agents?

A query resolution platform may need to perform several different tasks before returning a response.

For example, a question may be unclear, require additional context, or need information from multiple document passages.

A multi-agent approach provides a way to separate these responsibilities.

Potential benefits include:

- Separation of responsibilities.
- Easier maintenance of individual components.
- More organised query processing.
- Support for clarification and follow-up questions.
- Flexibility to improve individual components independently.

However, multiple agents also introduce additional coordination and communication complexity. Their use should be justified by the requirements of the application.

### 6.3 Proposed Agent Roles

The project proposes five specialised agent roles.

**1. Query Understanding Agent**

Responsible for analysing the user's question.

Its tasks include identifying query intent, extracting important keywords, understanding context, and determining whether the question requires clarification.

**2. Retrieval Agent**

Responsible for searching the knowledge base.

It converts the query into an embedding, performs semantic similarity search, and returns relevant document chunks with their source information.

**3. Response Generation Agent**

Responsible for preparing natural-language answers using retrieved document content.

It uses an LLM or foundation model to generate responses grounded in the retrieved information.

**4. Clarification Agent**

Responsible for handling incomplete or ambiguous questions.

It requests additional information from the user and helps refine the query before another retrieval attempt.

**5. Conversation Memory Agent**

Responsible for maintaining useful information from the ongoing conversation.

It provides relevant previous context so that follow-up questions can be understood more effectively.

These are proposed logical agent responsibilities. They are not yet implemented as separate autonomous agents in the current prototype.

### 6.4 Agent Orchestration

Agent orchestration refers to the coordination and management of interactions between different agents.

A Multi-Agent Orchestrator acts as the central controller that determines which agent should perform a task and when information should be passed between them.

For this project, a centrally coordinated workflow is proposed.

The basic process is:

1. The user submits a question.
2. The Conversation Memory Agent provides relevant context.
3. The Query Understanding Agent analyses the question.
4. The orchestrator determines whether clarification is needed.
5. If clarification is required, the Clarification Agent interacts with the user.
6. Otherwise, the Retrieval Agent searches the knowledge base.
7. Retrieved information is passed to the Response Generation Agent.
8. The generated response is presented to the user with available source references.

### 6.5 Orchestration Patterns

Some common approaches to agent coordination include:

**Sequential Orchestration**

Tasks are performed in a defined order, with the output of one component passed to the next.

This is suitable when one task depends on the completion of an earlier task.

**Conditional Orchestration**

The next component is selected based on a condition or decision.

For example, an unclear query may be sent to a Clarification Agent instead of directly proceeding to retrieval.

**Parallel Orchestration**

Independent tasks are executed at the same time, and their results are combined later.

This can be useful when multiple independent information sources need to be examined.

**Iterative Orchestration**

A task is repeated when the initial result is insufficient.

For example, the system may refine a query and perform retrieval again if the first attempt does not return useful information.

The proposed project architecture primarily uses sequential and conditional orchestration, with the possibility of iterative retrieval improvements in future development.

## 7. Web Speech API Integration

### 7.1 Introduction

The Web Speech API is a browser-based technology that provides speech recognition and speech synthesis capabilities.

It can be used to support voice-based interaction in web applications.

The API has two major areas:

- Speech Recognition, commonly used for speech-to-text.
- Speech Synthesis, commonly used for text-to-speech.

### 7.2 Speech-to-Text

Speech-to-text converts spoken words into written text.

The Web Speech API provides the `SpeechRecognition` interface for this functionality.

In the proposed platform, users will be able to speak a question instead of typing it.

The recognised text can then be submitted to the normal query processing pipeline.

Proposed workflow:

1. The user activates the microphone option.
2. The browser requests the required microphone permission.
3. The speech recognition service processes the spoken input.
4. Recognised speech is converted into text.
5. The text is passed to the query resolution system.

### 7.3 Text-to-Speech

Text-to-speech converts written text into spoken output.

The Web Speech API provides the `SpeechSynthesis` interface for this functionality.

In the proposed platform, generated responses can be converted into speech so users can listen to the answers.

Proposed workflow:

1. The system generates a response.
2. The response text is passed to the speech synthesis interface.
3. The browser uses an available speech voice.
4. The response is played as audio.

### 7.4 Benefits of Voice Integration

Voice interaction can provide:

- An alternative to typing questions.
- More accessible interaction for users.
- A convenient way to listen to generated responses.
- Support for hands-free interaction where appropriate.

### 7.5 Technical Considerations

The Web Speech API has browser-dependent support.

Speech recognition is not supported consistently across all major browsers. In some browsers, recognition uses a server-based service, meaning audio may be sent to an external service for processing.

Speech synthesis has broader browser support.

Therefore, the proposed implementation should check browser compatibility, handle permission requests, and provide a text-based alternative when voice functionality is unavailable.

Voice integration is part of the proposed architecture and has not yet been implemented in the current prototype.

## 8. Technology Selection and Design Decisions

The following technologies and approaches have been selected for the initial implementation.

| Component | Selected Technology | Reason |
|---|---|---|
| Programming Language | Python 3.11 | Supports document processing, embeddings, and retrieval logic |
| User Interface | Streamlit | Provides a simple interface for uploading documents and testing queries |
| PDF Extraction | pypdf | Extracts text from PDF documents |
| DOCX Extraction | python-docx | Supports paragraph and table extraction |
| TXT Processing | Python file decoding | Reads text documents |
| CSV Processing | Built-in csv module | Reads structured rows and columns |
| Chunking | Custom Python implementation | Provides control over chunk size and overlap |
| Embedding Model | all-MiniLM-L6-v2 | Converts text into semantic vectors |
| Storage | SQLite | Provides persistent local storage |
| Similarity Search | Custom cosine similarity | Ranks retrieved chunks based on semantic distance |

### 8.1 Design Considerations

The initial implementation focuses on establishing a working document ingestion and semantic retrieval pipeline.

Streamlit was selected for the interface because it supports rapid development of Python-based applications.

SQLite was selected for local storage, while custom cosine similarity provides the initial retrieval mechanism.

The architecture separates document processing, chunking, storage, and retrieval into individual modules. This makes it easier to maintain and extend the application.

Future development may introduce LLM-based response generation, dedicated vector storage, multi-agent orchestration, conversation memory, and voice interaction.

## 9. Key Findings from the Research

The research produced the following findings:

1. RAG combines information retrieval with language generation to provide responses grounded in external knowledge sources.
2. Document ingestion is an important stage because the quality of extracted and indexed content affects retrieval results.
3. Embeddings allow text to be compared based on semantic meaning rather than exact keyword matches.
4. Chunk size and overlap influence the context and relevance of retrieved passages.
5. Vector search supports semantic retrieval by comparing numerical representations of queries and documents.
6. Multi-agent architecture provides a way to separate query resolution responsibilities into specialised components.
7. An orchestrator is required to coordinate agent execution and manage conditional workflows.
8. The Web Speech API provides speech recognition and synthesis capabilities, but browser compatibility and privacy considerations must be taken into account.
9. Retrieval evaluation is necessary to identify ranking weaknesses and determine whether the system retrieves useful information.

## 10. Application of Research to the Project

The research findings have been applied to the development of the initial prototype.

The document ingestion module extracts text from PDF, DOCX, TXT, and CSV files.

The extracted text is cleaned and divided into chunks using a configurable character-based chunking strategy.

The Sentence Transformer model generates embeddings for the chunks, which are stored in SQLite along with their content and metadata.

When a user submits a question, the system generates a query embedding and compares it with stored embeddings using cosine similarity.

The retrieved passages are ranked according to cosine distance and displayed through the Streamlit interface.

The research on multi-agent orchestration, response generation, conversation memory, and voice interaction provides the technical foundation for the proposed future development stages.

## 11. Conclusion

The technical study established an understanding of the major concepts required to develop an AI-based knowledge retrieval platform.

RAG, embeddings, semantic similarity, chunking, and vector search form the foundation of the document retrieval process.

Multi-agent query resolution provides a proposed structure for managing different stages of user interaction, while the Web Speech API offers possibilities for voice-based input and output.

The research findings guided the initial technology selection and system architecture.

The current prototype demonstrates the initial document ingestion and semantic retrieval capabilities. The remaining concepts provide a foundation for extending the system through subsequent development milestones.

## 12. References

1. Microsoft Learn, *Retrieval-Augmented Generation (RAG) and Indexes*  
   https://learn.microsoft.com/en-us/azure/foundry/concepts/retrieval-augmented-generation

2. MDN Web Docs, *Web Speech API*  
   https://developer.mozilla.org/en-US/docs/Web/API/Web_Speech_API

3. MDN Web Docs, *Using the Web Speech API*  
   https://developer.mozilla.org/en-US/docs/Web/API/Web_Speech_API/Using_the_Web_Speech_API

4. MDN Web Docs, *SpeechRecognition*  
   https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition

5. MDN Web Docs, *SpeechSynthesis*  
   https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis

6. Sentence Transformers, *all-MiniLM-L6-v2 Model*  
   https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2