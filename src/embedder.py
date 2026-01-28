"""Embedding generation and vector storage using LangChain and OpenAI.

Supports both ChromaDB (local) and MongoDB Atlas (cloud) backends.
"""

from typing import List, Union
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

import config

# Lazy imports for vector stores
_chroma_store = None
_mongodb_store = None


def get_embeddings_model() -> OpenAIEmbeddings:
    """Get the OpenAI embeddings model."""
    return OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY
    )


def get_chroma_store():
    """Get the ChromaDB vector store (local)."""
    global _chroma_store
    if _chroma_store is None:
        from langchain_chroma import Chroma

        # Ensure directory exists
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)

        _chroma_store = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=get_embeddings_model(),
            persist_directory=str(config.CHROMA_DIR)
        )
    return _chroma_store


def get_mongodb_store():
    """Get the MongoDB Atlas Vector Search store (cloud)."""
    global _mongodb_store
    if _mongodb_store is None:
        from langchain_mongodb import MongoDBAtlasVectorSearch
        from pymongo import MongoClient

        client = MongoClient(config.MONGO_DB_URL)
        collection = client[config.MONGO_DB_NAME][config.MONGO_COLLECTION_NAME]

        _mongodb_store = MongoDBAtlasVectorSearch(
            collection=collection,
            embedding=get_embeddings_model(),
            index_name=config.MONGO_INDEX_NAME,
            text_key="text",
            embedding_key="embedding"
        )
    return _mongodb_store


def get_vector_store():
    """
    Get the configured vector store.

    Returns:
        Vector store instance (ChromaDB or MongoDB based on config)
    """
    if config.VECTOR_STORE == "chroma":
        return get_chroma_store()
    elif config.VECTOR_STORE == "mongodb":
        return get_mongodb_store()
    else:
        raise ValueError(f"Unknown vector store: {config.VECTOR_STORE}")


def embed_and_store_documents(documents: List[Document], batch_size: int = 100) -> int:
    """
    Embed documents and store them in the configured vector store.

    Args:
        documents: List of Document objects to embed and store
        batch_size: Number of documents to process at a time

    Returns:
        Number of documents stored
    """
    if not documents:
        print("No documents to embed")
        return 0

    vector_store = get_vector_store()
    store_type = config.VECTOR_STORE

    # Process in batches
    total_stored = 0
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        print(f"Processing batch {i // batch_size + 1} ({len(batch)} documents)...")

        try:
            vector_store.add_documents(batch)
            total_stored += len(batch)
            print(f"  Stored {len(batch)} documents in {store_type}")
        except Exception as e:
            print(f"  Error storing batch: {e}")

    print(f"\nTotal documents embedded and stored: {total_stored}")
    return total_stored


def clear_collection() -> int:
    """
    Clear all documents from the collection.

    Returns:
        Number of documents deleted
    """
    if config.VECTOR_STORE == "chroma":
        # ChromaDB: delete and recreate collection
        global _chroma_store
        from langchain_chroma import Chroma
        import shutil

        # Close existing store
        _chroma_store = None

        # Remove the directory
        if config.CHROMA_DIR.exists():
            shutil.rmtree(config.CHROMA_DIR)
            print(f"Cleared ChromaDB collection at {config.CHROMA_DIR}")

        return 0  # ChromaDB doesn't return count

    elif config.VECTOR_STORE == "mongodb":
        from pymongo import MongoClient
        client = MongoClient(config.MONGO_DB_URL)
        collection = client[config.MONGO_DB_NAME][config.MONGO_COLLECTION_NAME]
        result = collection.delete_many({})
        print(f"Deleted {result.deleted_count} documents from MongoDB")
        return result.deleted_count

    return 0


def get_document_count() -> int:
    """Get the number of documents in the collection."""
    if config.VECTOR_STORE == "chroma":
        store = get_chroma_store()
        # ChromaDB collection count
        return store._collection.count()

    elif config.VECTOR_STORE == "mongodb":
        from pymongo import MongoClient
        client = MongoClient(config.MONGO_DB_URL)
        collection = client[config.MONGO_DB_NAME][config.MONGO_COLLECTION_NAME]
        return collection.count_documents({})

    return 0


if __name__ == "__main__":
    print(f"Using vector store: {config.VECTOR_STORE}")

    # Test embedding
    from src.ingest import load_all_documents
    from src.chunker import chunk_documents

    # Load and chunk documents
    documents = load_all_documents()
    if documents:
        chunked = chunk_documents(documents)

        # Test with a small sample
        sample = chunked[:5]
        print(f"\nTesting with {len(sample)} chunks...")

        # Embed and store
        stored = embed_and_store_documents(sample)
        print(f"Stored {stored} documents")

        # Check count
        count = get_document_count()
        print(f"Total documents in collection: {count}")
