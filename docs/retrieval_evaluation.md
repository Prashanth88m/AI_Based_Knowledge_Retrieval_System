# Retrieval Evaluation Report

## 1. Introduction

This document describes the testing and evaluation of the initial Retrieval-Augmented Generation (RAG) retrieval prototype developed as part of the project **AI-Based Knowledge Retrieval Platform with Query Resolution System**.

The purpose of the evaluation is to verify whether the system can retrieve relevant information from uploaded documents using semantic similarity search.

The evaluation covers multiple document formats and knowledge domains, including Artificial Intelligence, Cybersecurity, Machine Learning and Data Analytics.

## 2. Testing Environment

The following technologies were used in the retrieval prototype:

| Component            | Technology                             |
| -------------------- | -------------------------------------- |
| Frontend             | Streamlit                              |
| Programming Language | Python 3.11                            |
| Embedding Model      | sentence-transformers/all-MiniLM-L6-v2 |
| Text Processing      | Custom character-based chunking        |
| Database             | SQLite                                 |
| Embedding Storage    | JSON-serialized vectors                |
| Retrieval Method     | Cosine similarity                      |
| Search Ranking       | Cosine distance, ascending order       |

The system uses a chunk size of 800 characters and an overlap of 120 characters by default.

## 3. Test Documents

Four sample documents were uploaded and indexed to evaluate document ingestion and retrieval.

| Document                                            | Format | Knowledge Domain             |
| --------------------------------------------------- | ------ | ---------------------------- |
| Artificial Intelligence and Retrieval               | PDF    | AI and RAG                   |
| Cybersecurity Fundamentals and Information Security | DOCX   | Cybersecurity                |
| Machine Learning Fundamentals                       | TXT    | Machine Learning             |
| Data Analytics and Database Management              | CSV    | Data Analytics and Databases |

All four formats were successfully processed by the ingestion workflow.

## 4. Evaluation Methodology

The evaluation was performed by entering questions into the Streamlit application and examining the retrieved passages.

The system converts the query into an embedding and compares it with stored document-chunk embeddings using cosine similarity.

The results are sorted by cosine distance in ascending order.

**Distance interpretation:**

- A lower distance indicates greater similarity between the query and the retrieved passage.
- A higher distance indicates lower similarity.
- Distance is not an accuracy percentage.
- The actual content of each retrieved passage must also be examined to determine its relevance.

The following retrieval levels were considered:

- **Top-1:** Examines the first retrieved passage.
- **Top-3:** Examines the first three retrieved passages.
- **Top-5:** Examines the first five retrieved passages.

## 5. Initial Retrieval Tests

Eight initial questions were used to evaluate the retrieval system.

| No. | Test Question                                                    | Expected Domain     | Best Result Distance | Observation                                              |
| --- | ---------------------------------------------------------------- | ------------------- | -------------------: | -------------------------------------------------------- |
| 1   | What is Retrieval-Augmented Generation?                          | AI and RAG          |               0.3400 | Relevant passage retrieved first                         |
| 2   | Why is text overlap used in document chunking?                   | AI and RAG          |               0.2674 | Relevant passage retrieved first                         |
| 3   | What are the three principles of the CIA Triad?                  | Cybersecurity       |               0.3211 | Relevant passage retrieved first                         |
| 4   | What is the difference between authentication and authorisation? | Cybersecurity       |               0.3735 | Relevant passage retrieved first                         |
| 5   | What are the three major types of machine learning?              | Machine Learning    |               0.3025 | Relevant passage retrieved first                         |
| 6   | What is overfitting in machine learning?                         | Machine Learning    |               0.4411 | Relevant passage retrieved first                         |
| 7   | What is predictive analytics, and what is it used for?           | Data Analytics      |               0.5356 | Relevant passage found at rank 3                         |
| 8   | What is the purpose of a primary key in a database?              | Database Management |               0.7136 | No sufficiently complete relevant passage found in Top-5 |

### 5.1 Observations

**Test 1: Retrieval-Augmented Generation**

The system retrieved a passage directly explaining RAG and its workflow from the Artificial Intelligence PDF. The result was considered relevant.

**Test 2: Text Overlap in Chunking**

The first result explained how overlapping text preserves context between neighbouring chunks. The system successfully retrieved the expected information.

**Test 3: CIA Triad**

The first result correctly identified Confidentiality, Integrity and Availability and provided explanations of all three principles.

**Test 4: Authentication and Authorisation**

The first result explained authentication as identity verification and authorisation as determining the permissions granted to an authenticated user. Both concepts were retrieved together.

**Test 5: Types of Machine Learning**

The first result identified supervised learning, unsupervised learning and reinforcement learning. The expected information was retrieved successfully.

**Test 6: Overfitting**

The first result provided the definition of overfitting and explained how an overfitted model may perform poorly on unseen data.

**Test 7: Predictive Analytics**

The first two results contained Machine Learning information related to prediction. However, the relevant Data Analytics CSV passage appeared at rank 3. It defined predictive analytics as using historical data to estimate future outcomes.

This indicates that the correct information was retrieved, but its ranking could be improved.

**Test 8: Primary Key**

The system returned five passages, but none provided a sufficiently complete explanation of the purpose of a primary key. One passage contained a partial reference to uniquely identifying records, but it was not sufficient to answer the question reliably.

This test highlighted a limitation in the current retrieval system.

## 6. Additional Top-5 Retrieval Evaluation

Three additional questions were selected to examine retrieval performance across different knowledge domains.

For each question, the application was configured to return five passages. The same ranking was then examined at Top-1, Top-3 and Top-5.

### 6.1 Test A: Cybersecurity

**Question:** What is the difference between symmetric and asymmetric encryption?

| Rank | Cosine Distance | Relevance                         |
| ---- | --------------: | --------------------------------- |
| 1    |          0.4156 | Highly relevant                   |
| 2    |          0.5434 | Relevant                          |
| 3    |          0.7640 | Partially relevant                |
| 4    |          0.7960 | General cybersecurity information |
| 5    |          0.8178 | Unrelated information             |

**Observation:** The first result directly explained symmetric encryption as using the same secret key and asymmetric encryption as using a related public and private key pair.

The relevant passage appeared at rank 1.

Evaluation:

- Top-1: Relevant result found.
- Top-3: Relevant result found.
- Top-5: Relevant result found.

### 6.2 Test B: Machine Learning

**Question:** How does supervised learning differ from unsupervised learning?

| Rank | Cosine Distance | Relevance          |
| ---- | --------------: | ------------------ |
| 1    |          0.3346 | Highly relevant    |
| 2    |          0.4795 | Relevant           |
| 3    |          0.5155 | Highly relevant    |
| 4    |          0.5722 | Partially relevant |
| 5    |          0.6065 | Partially relevant |

**Observation:** The first result explained that supervised learning uses labelled datasets, whereas unsupervised learning works with datasets without predefined output labels. The third result provided additional details and examples of unsupervised learning.

The expected information appeared within the first result.

Evaluation:

- Top-1: Relevant result found.
- Top-3: Relevant result found.
- Top-5: Relevant result found.

### 6.3 Test C: Data Analytics

**Question:** What is the difference between descriptive analytics and diagnostic analytics?

| Rank | Cosine Distance | Relevance                              |
| ---- | --------------: | -------------------------------------- |
| 1    |          0.5316 | Highly relevant                        |
| 2    |          0.6126 | Partially relevant                     |
| 3    |          0.6555 | Mostly unrelated database information  |
| 4    |          0.7246 | Unrelated Machine Learning information |
| 5    |          0.7750 | Unrelated Machine Learning information |

**Observation:** The first result correctly explained that descriptive analytics examines historical data to understand what happened, while diagnostic analytics investigates why an event occurred.

Both definitions were available in the first retrieved passage.

Evaluation:

- Top-1: Relevant result found.
- Top-3: Relevant result found.
- Top-5: Relevant result found.

### 6.4 Test D: Procedural Query

**Question:** What steps are involved in processing an uploaded document before it can be searched?

| Rank | Cosine Distance | Relevance |
| ---- | --------------: | -------------------------------------- |
| 1 | 0.5000 | Highly relevant |
| 2 | 0.5034 | Highly relevant |
| 3 | 0.6650 | Partially relevant |
| 4 | 0.6814 | Related to retrieval evaluation |
| 5 | 0.7081 | Relevant to chunking and embeddings |

**Observation:** The first result retrieved the document ingestion sequence, including document upload, text extraction, text cleaning, text chunking, embedding generation and storage. The second result also contained relevant information about the ingestion process in a RAG system.

The expected procedural information was retrieved at rank 1.

Evaluation:

- Top-1: Relevant result found.
- Top-3: Relevant result found.
- Top-5: Relevant result found.

#### 6.5 Test F: Unavailable-Information Query

**Query:** What are the seven wonders of the world?

**Purpose:** To test whether the retrieval pipeline can identify when requested information is absent from the uploaded knowledge base.

**Top-5 Retrieval Results:**

| Rank | Source | Distance | Relevance |
|---|---|---:|---|
| 1 | Machine_Learning_Test.txt | 0.8380 | Irrelevant |
| 2 | Artificial Intelligence and Retrieval.pdf | 0.8642 | Irrelevant |
| 3 | Machine_Learning_Test.txt | 0.8693 | Irrelevant |
| 4 | test_knowledge.txt | 0.8744 | Irrelevant |
| 5 | Machine_Learning_Test.txt | 0.8776 | Irrelevant |

**Observation:**

The system returned passages related to artificial intelligence and machine learning. None of the retrieved passages contained information about the Seven Wonders of the World.

**Result:** No relevant answer retrieved within Top-5.

**Conclusion:**

The test demonstrates that the retrieval pipeline returns the closest available passages even when the requested information is absent from the knowledge base. The current implementation does not yet include a mechanism to identify unavailable information and provide an appropriate fallback response.

## 7. Evaluation Summary

A total of 14 manual retrieval tests were conducted using sample knowledge-base documents from four domains: Artificial Intelligence and RAG, Cybersecurity, Machine Learning, and Data Analytics.

### 7.1 Test Distribution

| Test Category | Number of Tests |
|---|---:|
| Initial factual and conceptual queries | 8 |
| Additional factual and comparative queries | 3 |
| Procedural query | 1 |
| Unavailable-information queries | 2 |
| **Total** | **14** |

### 7.2 Retrieval Performance

| Evaluation Outcome | Number of Tests |
|---|---:|
| Relevant information retrieved at Rank 1 | 10 |
| Relevant information retrieved below Rank 1 but within Top-3 | 1 |
| No sufficiently relevant answer retrieved within Top-5 | 3 |
| **Total** | **14** |

The retrieval pipeline successfully retrieved relevant information at Rank 1 for most tested factual, conceptual, comparative and procedural questions. One initial query about predictive analytics retrieved the relevant information at Rank 3.

Three tests did not retrieve a sufficiently relevant answer within the Top-5 results. These included one database-related question and two unavailable-information queries.

### 7.3 Key Observations

1. The system performed well on questions whose answers were available in the uploaded documents.
2. Relevant passages were generally ranked near the top of the retrieval results.
3. The system successfully retrieved information across multiple document formats and knowledge domains.
4. Some queries returned related but incomplete or less relevant passages.
5. Unavailable-information tests demonstrated that the current implementation does not reliably identify when the knowledge base lacks the requested information.
6. The retrieval pipeline currently ranks passages using cosine similarity but does not implement a confidence threshold or answer-generation mechanism.

### 7.4 Overall Evaluation

The manual evaluation indicates that the initial RAG retrieval prototype can identify relevant passages from a small multi-domain knowledge base. However, retrieval performance can vary depending on the wording and subject of the query.

The results provide a useful baseline for further improvements, including relevance filtering, unavailable-information detection, response generation with source references and multi-agent query resolution in subsequent milestones.

**Evaluation Scope:** This was a small manual evaluation using 14 queries. The results should be treated as an initial functional assessment rather than a formal benchmark of retrieval accuracy.

## 8. Limitations Identified

The evaluation identified the following limitations in the current prototype:

1. **Ranking inconsistencies:** Some relevant passages may appear below less relevant passages.
2. **No relevance threshold:** The system returns the nearest available passages even when their similarity is relatively low.
3. **No unavailable-information detection:** The current system does not reliably identify when the uploaded documents do not contain an answer.
4. **Chunk boundary limitations:** Important information may be split across neighbouring chunks, making individual retrieved passages incomplete.
5. **No generated answers:** The current prototype retrieves relevant passages but does not generate a final natural-language answer using an LLM.
6. **No source citation mechanism:** Although the source filename is displayed, structured citations and references to specific document sections have not yet been implemented.

## 9. Proposed Improvements

The following improvements are proposed for subsequent development milestones:

- Introduce a relevance threshold to identify low-confidence retrieval results.
- Improve chunking strategies to preserve contextual information.
- Explore reranking techniques to improve the ordering of retrieved passages.
- Implement response generation using retrieved document context.
- Add source references and citations to generated responses.
- Introduce query understanding and clarification mechanisms.
- Implement conversation memory and multi-agent orchestration.
- Expand the evaluation dataset with additional documents and questions.

## 10. Conclusion

The initial retrieval prototype successfully demonstrates document ingestion, text extraction, chunking, embedding generation, persistent storage and semantic retrieval.

Testing across PDF, DOCX, TXT and CSV documents demonstrated that the system can retrieve relevant information from multiple knowledge domains.

The additional Top-5 evaluation showed that relevant passages could be ranked first for the selected cybersecurity, machine learning and data analytics queries. At the same time, the initial tests revealed ranking inconsistencies and limitations in handling queries for which sufficiently complete information was not retrieved.

The current implementation therefore establishes a functional baseline for the knowledge retrieval component. Further development will focus on improving retrieval reliability, introducing response generation, adding citations and implementing the proposed multi-agent architecture.
