import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.analytics import (
    ANALYTICS_DB_PATH,
    get_analytics_summary,
    get_knowledge_gaps,
    get_recent_queries,
    get_recurring_themes,
    initialize_analytics_db,
    log_query,
)
from src.document_loader import extract_document
from src.orchestrator import orchestrate_query
from src.text_chunker import split_document
from src.vector_store import (
    DB_PATH,
    add_chunks,
    clear_knowledge_base,
    get_knowledge_base_overview,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_analytics_db()
    yield


app = FastAPI(title="NEXUS API", version="1.0.0", lifespan=lifespan)

# Supports localhost + Vercel production/preview URLs + custom ALLOWED_ORIGINS env var
_env_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        *_env_origins,
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)
    conversation_context: str = ""
    top_k: int = 3
    min_relevance_score: float = 0.30


def _ingest_single_file(upload: UploadFile) -> dict:
    if not upload.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    filename = Path(upload.filename).name
    extension = Path(filename).suffix.lower()
    allowed_extensions = {".pdf", ".docx", ".txt", ".csv"}

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"{filename}: unsupported format. Allowed: PDF, DOCX, TXT, CSV.",
        )

    try:
        file_bytes = upload.file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail=f"{filename} is empty.")

        document = extract_document(filename, file_bytes)
        chunks = split_document(document, chunk_size=800, overlap=120)
        if not chunks:
            raise HTTPException(
                status_code=422,
                detail=f"No readable content found in {filename}.",
            )

        add_chunks(chunks, filename)
        return {"filename": filename, "chunks_created": len(chunks)}
    finally:
        upload.file.close()


@app.get("/")
def home():
    return {"status": "online", "message": "NEXUS API is running"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "NEXUS API",
        "analytics_db": ANALYTICS_DB_PATH.name,
    }


@app.post("/chat")
def chat(request: ChatRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    try:
        response = orchestrate_query(
            query,
            top_k=request.top_k,
            min_relevance_score=request.min_relevance_score,
            conversation_context=request.conversation_context,
        )

        try:
            log_query(response)
        except Exception as exc:
            print(f"Analytics logging error: {exc}")

        return response.to_dict()
    except Exception as exc:
        print(f"NEXUS API error: {exc}")
        raise HTTPException(
            status_code=500,
            detail="The NEXUS knowledge workflow could not be completed.",
        )


# Legacy single-file endpoint
@app.post("/upload")
def upload_document(file: UploadFile = File(...)):
    try:
        result = _ingest_single_file(file)
        return {
            "status": "success",
            "message": "Document uploaded and indexed successfully.",
            **result,
        }
    except HTTPException:
        raise
    except Exception as exc:
        print(f"Document ingestion error: {exc}")
        raise HTTPException(status_code=500, detail="Document processing failed.")


# Multi-file endpoint expected by React frontend
@app.post("/documents/upload")
def upload_documents(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    uploaded = []
    errors = []
    for upload in files:
        try:
            uploaded.append(_ingest_single_file(upload))
        except HTTPException as exc:
            errors.append(f"{upload.filename or 'file'}: {exc.detail}")
        except Exception as exc:
            print(f"Document ingestion error ({upload.filename}): {exc}")
            errors.append(f"{upload.filename or 'file'}: processing failed.")

    if not uploaded and errors:
        raise HTTPException(status_code=400, detail="; ".join(errors))

    total_chunks = sum(item["chunks_created"] for item in uploaded)
    msg = f"Indexed {len(uploaded)} document(s) ({total_chunks} chunks)."
    if errors:
        msg += f" Warnings: {'; '.join(errors)}"

    return {
        "status": "success" if not errors else "partial",
        "message": msg,
        "uploaded": uploaded,
        "errors": errors,
        "total_chunks_created": total_chunks,
    }


@app.get("/documents")
def get_documents():
    try:
        raw_docs = get_knowledge_base_overview()
        documents = []
        for item in raw_docs:
            doc = dict(item)
            name = doc.get("filename") or doc.get("name") or doc.get("source") or "Document"
            doc.setdefault("filename", name)
            doc.setdefault("name", name)
            doc.setdefault("source", name)
            doc.setdefault("chunk_count", doc.get("chunks", 0))
            documents.append(doc)

        return {
            "documents": documents,
            "total_documents": len(documents),
            "total_chunks": sum(int(item["chunk_count"] or 0) for item in documents),
        }
    except Exception as exc:
        print(f"Knowledge base error: {exc}")
        raise HTTPException(status_code=500, detail="Could not retrieve the knowledge base.")


@app.delete("/documents/{source_name:path}")
def delete_document(source_name: str):
    try:
        with sqlite3.connect(DB_PATH) as connection:
            cursor = connection.execute(
                "DELETE FROM knowledge_chunks WHERE source = ?",
                (source_name,),
            )
            deleted_chunks = cursor.rowcount
            connection.commit()

        if deleted_chunks == 0:
            raise HTTPException(
                status_code=404,
                detail="Document not found in the knowledge base.",
            )

        return {
            "status": "success",
            "message": "Document removed successfully.",
            "filename": source_name,
            "deleted_chunks": deleted_chunks,
        }
    except HTTPException:
        raise
    except Exception as exc:
        print(f"Document deletion error: {exc}")
        raise HTTPException(status_code=500, detail="Could not delete the document.")


@app.delete("/documents")
def delete_all_documents():
    try:
        clear_knowledge_base()
        return {"status": "success", "message": "Knowledge base cleared successfully."}
    except Exception as exc:
        print(f"Knowledge base clearing error: {exc}")
        raise HTTPException(status_code=500, detail="Could not clear the knowledge base.")


@app.get("/analytics")
def get_analytics(
    domain: str | None = Query(default=None),
    query_type: str | None = Query(default=None),
    confidence_level: str | None = Query(default=None),
    status: str | None = Query(default=None),
    days: int | None = Query(default=None, ge=1, le=365),
    limit: int = Query(default=20, ge=1, le=100),
):
    try:
        filters = {
            "domain": domain,
            "query_type": query_type,
            "confidence_level": confidence_level,
            "status": status,
            "days": days,
        }
        return {
            "summary": get_analytics_summary(**filters),
            "knowledge_gaps": get_knowledge_gaps(limit=10, **filters),
            "recurring_themes": get_recurring_themes(limit=10, **filters),
            "recent_queries": get_recent_queries(limit=limit, **filters),
            "applied_filters": {k: v for k, v in filters.items() if v is not None},
        }
    except Exception as exc:
        print(f"Analytics error: {exc}")
        raise HTTPException(status_code=500, detail="Could not retrieve analytics.")