"""
Build a Qdrant vector database from local documents (PDF / DOCX).

This is a drop-in replacement for the original create_chroma_db.py.
It reads documents from a folder, splits them into chunks, computes
embeddings via OpenAI, and stores everything in a local Qdrant database.

Usage:
    python scripts/create_qdrant_db.py

Before running:
    1. Set OPENAI_API_KEY in your .env file
    2. Put your PDF/DOCX files in the ./data folder
    3. Run this script

The resulting database is stored at ./qdrant_db (local files, no server needed).
"""

import os
import shutil

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# Load environment variables from the .env file
load_dotenv()

# ── Config ──────────────────────────────────────────────────────────────────
COLLECTION_NAME = "company_docs"
QDRANT_PATH = "./qdrant_db"
CHUNK_SIZE = 2000  # characters per chunk
OVERLAP = 500  # overlap between adjacent chunks


def _get_embedding_dimension(embeddings) -> int:
    """Measure the embedding dimension by encoding a short string."""
    return len(embeddings.embed_query("test"))


def create_qdrant_db(
    folder_path: str,
    db_path: str = QDRANT_PATH,
    delete_existing: bool = True,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
):
    """Create a Qdrant vector database from documents in folder_path.

    Args:
        folder_path: Path to folder containing PDF/DOCX files.
        db_path: Where to store the Qdrant database files.
        delete_existing: If True, remove any existing database first.
        chunk_size: Max characters per text chunk.
        overlap: Character overlap between consecutive chunks.

    Returns:
        QdrantVectorStore ready for querying.
    """
    # ── 1. Set up embeddings ────────────────────────────────────────────────
    embeddings = OpenAIEmbeddings(api_key=os.environ["OPENAI_API_KEY"])

    # ── 2. Create or clear the Qdrant database ──────────────────────────────
    if delete_existing and os.path.exists(db_path):
        shutil.rmtree(db_path)
        print(f"[Qdrant] Deleted existing database at {db_path}")

    client = QdrantClient(path=db_path)

    # Delete & recreate the collection if it exists
    existing_collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing_collections:
        client.delete_collection(COLLECTION_NAME)

    dim = _get_embedding_dimension(embeddings)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    print(
        f"[Qdrant] Created collection '{COLLECTION_NAME}' "
        f"(dimension={dim}, distance=COSINE)"
    )

    # ── 3. Build the vector store ────────────────────────────────────────────
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )

    # ── 4. Load & index documents ───────────────────────────────────────────
    file_count = 0
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if filename.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif filename.endswith(".docx"):
            loader = Docx2txtLoader(file_path)
        else:
            continue  # Skip unsupported file types

        document = loader.load()
        chunks = text_splitter.split_documents(document)

        # Add all chunks at once (Qdrant supports batch add)
        chunk_ids = vector_store.add_documents(chunks)
        file_count += 1
        print(
            f"[Qdrant] Indexed '{filename}' → {len(chunks)} chunks "
            f"(IDs: {chunk_ids[:3]}...)"
        )

    print(f"\n[Qdrant] Done! Indexed {file_count} files into {db_path}")
    return vector_store


# ═══════════════════════════════════════════════════════════════════════════════
# Quick test when run directly
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    folder_path = "./data"

    if not os.path.isdir(folder_path):
        print(
            f"[Qdrant] Folder '{folder_path}' not found. "
            f"Create it and add some PDF/DOCX files first."
        )
        exit(1)

    # Build the database
    vector_store = create_qdrant_db(folder_path=folder_path)

    # Test query
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    query = "What's my company's mission and values"
    similar_docs = retriever.invoke(query)

    print("\n" + "=" * 60)
    print(f"Test query: '{query}'")
    print("=" * 60)
    for i, doc in enumerate(similar_docs, start=1):
        print(f"\n🔹 Result {i}:\n{doc.page_content[:300]}...")
        source = doc.metadata.get("source", "unknown")
        print(f"   📄 Source: {source}")
