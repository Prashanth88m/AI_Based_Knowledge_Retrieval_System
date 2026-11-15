# Milestone 1 Implementation Plan

## M1.1 Research
- Explain RAG and its ingestion/retrieval/generation stages.
- Explain embeddings, semantic similarity, chunking and vector search.
- Document the five agent responsibilities and orchestration.
- Explain browser Web Speech API speech recognition and speech synthesis.

## M1.2 Architecture
- Maintain architecture diagram in `architecture.md`.
- Define document, chunk, embedding, query, retrieval-result and response schemas.
- Record technology choices and design decisions.

## M1.3 Ingestion
- Support PDF, DOCX, TXT and CSV.
- Extract and normalize text.
- Split into chunks with overlap.
- Generate embeddings.
- Persist vectors and source metadata in ChromaDB.

## M1.4 Retrieval and validation
- Search semantically over indexed chunks.
- Prepare two independent knowledge domains.
- Create factual, procedural, comparative and unavailable-information queries.
- Record whether the expected evidence appears in Top-1, Top-3 and Top-5.
- Report limitations and improvements.

## Initial evaluation definitions
- Top-k hit: at least one relevant chunk appears in the first k retrieved results.
- Top-k accuracy: number of test queries with a Top-k hit divided by total test queries.
- Keep the relevance judgement and expected source documented for every test query.
