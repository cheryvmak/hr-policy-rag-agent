import logging

from fastapi import FastAPI, HTTPException

from app.config import settings
from app.ingestion import get_vectorstore, ingest
from app.logging_conf import setup_logging
from app.rag_chain import answer_question
from app.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="HR Policy Assistant : Context-Aware Document RAG Agent",
    description="A Retrieval-Augmented Generation (RAG) assistant for querying "
    "HR policy documents with grounded, context-aware answers.",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        vectorstore = get_vectorstore()
        count = vectorstore._collection.count()
        return HealthResponse(status="ok", collection_count=count)
    except Exception:
        # Service is up even if nothing has been ingested yet.
        return HealthResponse(status="ok", collection_count=None)


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents():
    """Ingest all .pdf/.txt files from the configured documents directory
    and rebuild the vector index."""
    try:
        result = ingest()
        return IngestResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail="Ingestion failed. Check server logs.")


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Ask a question. Answer is grounded strictly in retrieved document chunks."""
    try:
        result = answer_question(request.question)
        return QueryResponse(**result)
    except Exception:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail="Query failed. Check server logs.")
