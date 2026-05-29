"""
ingest.py
---------
Pipeline: PDF loading → text splitting → OpenAI embeddings → ChromaDB storage

Usage:
    python ingest.py                          # uses defaults
    python ingest.py --data-dir data/pdf      # custom PDF folder
    python ingest.py --reset                  # wipe existing DB before re-ingesting
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

# LangSmith tracing (reads LANGSMITH_API_KEY, LANGSMITH_TRACING,
# LANGSMITH_PROJECT and LANGSMITH_ENDPOINT from .env automatically)
if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_API_KEY", os.getenv("LANGSMITH_API_KEY", ""))
    os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGSMITH_PROJECT", "physiotherapy-ingest"))
    os.environ.setdefault("LANGCHAIN_ENDPOINT", os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"))

BASE_DIR = Path(__file__).resolve().parent          # project root
DEFAULT_DATA_DIR = BASE_DIR / "data"                # contains pdf/ subfolder
DEFAULT_DB_DIR = BASE_DIR / "db" / "chroma_db"     # persisted vector store
COLLECTION_NAME = "physio_rag"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1 – Load PDFs
# ---------------------------------------------------------------------------
@traceable(name="load_documents", run_type="chain")
def load_documents(data_dir: Path):
    log.info("Loading PDFs from: %s", data_dir)
    loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
        use_multithreading=True,
    )
    docs = loader.load()
    if not docs:
        log.error("No PDF documents found in '%s'. Aborting.", data_dir)
        sys.exit(1)
    log.info("Loaded %d page(s) from %d PDF(s).", len(docs), len({d.metadata.get("source") for d in docs}))
    return docs


# ---------------------------------------------------------------------------
# Step 2 – Split into chunks
# ---------------------------------------------------------------------------
@traceable(name="split_documents", run_type="chain")
def split_documents(docs):
    log.info("Splitting documents into chunks (size=%d, overlap=%d)…", CHUNK_SIZE, CHUNK_OVERLAP)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    log.info("Created %d chunk(s).", len(chunks))
    return chunks


# ---------------------------------------------------------------------------
# Step 3 – Embed & store in ChromaDB
# ---------------------------------------------------------------------------
@traceable(name="build_vectorstore", run_type="chain")
def build_vectorstore(chunks, db_dir: Path, reset: bool = False):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        log.error("OPENAI_API_KEY not set. Add it to your .env file.")
        sys.exit(1)

    if reset and db_dir.exists():
        import shutil
        shutil.rmtree(db_dir)
        log.info("Existing vector store wiped: %s", db_dir)

    db_dir.mkdir(parents=True, exist_ok=True)
    log.info("Persisting ChromaDB to: %s", db_dir)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",   # cheapest; change to text-embedding-3-large for better recall
        openai_api_key=api_key,
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(db_dir),
        collection_name=COLLECTION_NAME,
    )

    count = vectorstore._collection.count()
    log.info("Vector store ready — %d vector(s) in collection '%s'.", count, COLLECTION_NAME)
    return vectorstore


# ---------------------------------------------------------------------------
# Step 4 – Smoke-test retrieval
# ---------------------------------------------------------------------------
@traceable(name="smoke_test", run_type="retriever")
def smoke_test(vectorstore):
    query = "What are the common causes of ligament tears?"
    log.info("Smoke test query: '%s'", query)
    results = vectorstore.similarity_search(query, k=3)
    for i, doc in enumerate(results, 1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        preview = doc.page_content[:120].replace("\n", " ")
        log.info("  [%d] %s (page %s): %s…", i, Path(src).name, page, preview)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB for physiotherapy RAG.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Root folder to search for PDFs (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_DB_DIR,
        help=f"ChromaDB persist directory (default: {DEFAULT_DB_DIR})",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the vector store from scratch.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    log.info("=== Physiotherapy RAG — Ingestion Pipeline ===")
    log.info("Data dir     : %s", args.data_dir)
    log.info("DB dir       : %s", args.db_dir)
    log.info("Reset        : %s", args.reset)
    tracing_on = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    project = os.getenv("LANGCHAIN_PROJECT", "—")
    log.info("LangSmith    : %s (project: %s)", "ENABLED" if tracing_on else "DISABLED", project)

    docs = load_documents(args.data_dir)
    chunks = split_documents(docs)
    vectorstore = build_vectorstore(chunks, args.db_dir, reset=args.reset)
    smoke_test(vectorstore)

    log.info("=== Ingestion complete ===")


if __name__ == "__main__":
    main()
