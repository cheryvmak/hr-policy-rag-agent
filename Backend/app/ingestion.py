
import logging
import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

logger = logging.getLogger(__name__)

_embeddings = None

_CHROMA_CLIENT_SETTINGS = chromadb.config.Settings(anonymized_telemetry=False)

# Chroma defaults new collections to squared-L2 distance, whose scale doesn't
# match MAX_DISTANCE_THRESHOLD (written assuming cosine distance, range [0, 2]).
# Force cosine distance explicitly so the guardrail threshold means what it says.
_COSINE_COLLECTION_METADATA = {"hnsw:space": "cosine"}


def get_embeddings() -> HuggingFaceEmbeddings:
    """Lazily instantiate the embedding model once and reuse it (it's expensive to load)."""
    global _embeddings
    if _embeddings is None:
        logger.info("Loading embedding model: %s", settings.embedding_model)
        # normalize_embeddings=True makes vectors unit-length, which is what
        # makes cosine distance (used below) behave predictably in [0, 2].
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def load_documents(source_dir: str):
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Documents directory not found: {source_dir}")

    pdf_loader = DirectoryLoader(
        source_dir, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=False
    )
    txt_loader = DirectoryLoader(
        source_dir, glob="**/*.txt", loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8", "autodetect_encoding": True},
        show_progress=False,
    )

    docs = pdf_loader.load() + txt_loader.load()
    return docs


def ingest(source_dir: str | None = None) -> dict:
    """Run the full ingestion pipeline and (re)build the Chroma collection.

    Returns a summary dict: {files_ingested, chunks_added, collection}.
    """
    source_dir = source_dir or settings.documents_dir

    docs = load_documents(source_dir)
    if not docs:
        raise ValueError(f"No .pdf or .txt files found in {source_dir}")

    file_count = len({d.metadata.get("source") for d in docs})
    logger.info("Loaded %d document(s) from %s", file_count, source_dir)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split into %d chunk(s)", len(chunks))

    embeddings = get_embeddings()

    # Rebuild the collection from scratch so re-ingesting doesn't duplicate data.
    Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=settings.chroma_persist_dir,
        client_settings=_CHROMA_CLIENT_SETTINGS,
    ).delete_collection()

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=settings.collection_name,
        persist_directory=settings.chroma_persist_dir,
        client_settings=_CHROMA_CLIENT_SETTINGS,
        collection_metadata=_COSINE_COLLECTION_METADATA,
    )

    logger.info("Ingestion complete. Persisted to %s", settings.chroma_persist_dir)
    return {
        "files_ingested": file_count,
        "chunks_added": len(chunks),
        "collection": settings.collection_name,
    }


def get_vectorstore() -> Chroma:
    """Load the existing persisted Chroma collection for querying."""
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
        client_settings=_CHROMA_CLIENT_SETTINGS,
        collection_metadata=_COSINE_COLLECTION_METADATA,
    )
