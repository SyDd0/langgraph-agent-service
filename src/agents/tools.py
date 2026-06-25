import math
import os
import re

import numexpr
from langchain_core.tools import BaseTool, tool
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# ═══════════════════════════════════════════════════════════════════════════════
# Calculator Tool
# ═══════════════════════════════════════════════════════════════════════════════


def calculator_func(expression: str) -> str:
    """Calculates a math expression using numexpr.

    Useful for when you need to answer questions about math using numexpr.
    This tool is only for math questions and nothing else. Only input
    math expressions.

    Args:
        expression (str): A valid numexpr formatted math expression.

    Returns:
        str: The result of the math expression.
    """

    try:
        local_dict = {"pi": math.pi, "e": math.e}
        output = str(
            numexpr.evaluate(
                expression.strip(),
                global_dict={},  # restrict access to globals
                local_dict=local_dict,  # add common mathematical functions
            )
        )
        return re.sub(r"^\[|\]$", "", output)
    except Exception as e:
        raise ValueError(
            f'calculator("{expression}") raised error: {e}.'
            " Please try again with a valid numerical expression"
        )


calculator: BaseTool = tool(calculator_func)
calculator.name = "Calculator"


# ═══════════════════════════════════════════════════════════════════════════════
# RAG / Vector Search Tool — Qdrant (replaces ChromaDB)
# ═══════════════════════════════════════════════════════════════════════════════

# Qdrant collection name (like a "table" in SQL)
COLLECTION_NAME = "company_docs"

# Where Qdrant stores its data on disk (same as ChromaDB's persist_directory)
QDRANT_PATH = "./qdrant_db"

# We use a module-level cache so we only create the retriever once
_retriever_cache = None


def format_contexts(docs):
    """Merge retrieved document chunks into one string."""
    return "\n\n".join(doc.page_content for doc in docs)


def _get_embedding_dimension(embeddings) -> int:
    """Figure out how many dimensions the embedding model produces.

    Different models produce different sizes. OpenAI text-embedding-ada-002
    produces 1536, text-embedding-3-small produces 1536, etc.
    We test it by embedding a short string and measuring.
    """
    test_embedding = embeddings.embed_query("test")
    return len(test_embedding)


def load_qdrant_retriever():
    """Create or load the Qdrant vector store and return a retriever.

    Qdrant supports local file storage (like ChromaDB's persist_directory),
    so there's NO need to install Docker or run a separate server.

    This is the key replacement for the original load_chroma_db() function.
    """
    global _retriever_cache
    if _retriever_cache is not None:
        return _retriever_cache

    try:
        embeddings = OpenAIEmbeddings()
    except Exception as e:
        raise RuntimeError(
            "Failed to initialize OpenAIEmbeddings. Ensure the OpenAI API key is set."
        ) from e

    # QdrantClient with `path` → stores data in local files (no server needed!)
    # This is Qdrant's equivalent to ChromaDB's persist_directory.
    client = QdrantClient(path=QDRANT_PATH)

    # Check if collection already exists (i.e., we already built the database)
    existing = [
        col.name
        for col in client.get_collections().collections
    ]

    if COLLECTION_NAME not in existing:
        # Auto-create the collection if it doesn't exist.
        # The embedding dimension tells Qdrant how big each vector is.
        dim = _get_embedding_dimension(embeddings)
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(
            f"[Qdrant] Created new collection '{COLLECTION_NAME}' "
            f"with dimension={dim} at {QDRANT_PATH}"
        )

    # Build the LangChain vector store wrapper
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    _retriever_cache = vector_store.as_retriever(search_kwargs={"k": 5})
    return _retriever_cache


def database_search_func(query: str) -> str:
    """Searches the company document knowledge base (Qdrant) for relevant info.

    Use this whenever you need to answer questions about internal company
    policies, handbooks, or procedures.
    """
    retriever = load_qdrant_retriever()
    documents = retriever.invoke(query)

    if not documents:
        return "No relevant documents found in the knowledge base."

    context_str = format_contexts(documents)
    return context_str


database_search: BaseTool = tool(database_search_func)
database_search.name = "Database_Search"
