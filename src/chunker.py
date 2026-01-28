"""Text chunking for documents using LangChain."""

from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

import config


def create_chunker() -> RecursiveCharacterTextSplitter:
    """
    Create a text splitter configured for vendor contracts.

    Uses larger chunk size and overlap for legal documents.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Chunk documents into smaller pieces while preserving metadata.

    Args:
        documents: List of Document objects to chunk

    Returns:
        List of chunked Document objects with preserved metadata
    """
    chunker = create_chunker()
    chunked_docs = chunker.split_documents(documents)

    # Add chunk index to metadata
    for i, doc in enumerate(chunked_docs):
        doc.metadata["chunk_index"] = i
        # Create a unique document ID
        doc.metadata["doc_id"] = f"{doc.metadata.get('vendor', 'unknown')}_{doc.metadata.get('filename', 'unknown')}_{doc.metadata.get('page', 0)}_{i}"

    print(f"Chunked {len(documents)} documents into {len(chunked_docs)} chunks")
    return chunked_docs


def chunk_text(text: str, metadata: dict = None) -> List[Document]:
    """
    Chunk a single text string into documents.

    Args:
        text: Text to chunk
        metadata: Optional metadata to attach to all chunks

    Returns:
        List of Document objects
    """
    chunker = create_chunker()
    texts = chunker.split_text(text)

    documents = []
    for i, chunk in enumerate(texts):
        doc_metadata = metadata.copy() if metadata else {}
        doc_metadata["chunk_index"] = i
        documents.append(Document(page_content=chunk, metadata=doc_metadata))

    return documents


if __name__ == "__main__":
    # Test chunking
    from ingest import load_all_documents

    documents = load_all_documents()
    if documents:
        chunked = chunk_documents(documents)
        print(f"\nSample chunk:")
        print(f"Content: {chunked[0].page_content[:300]}...")
        print(f"Metadata: {chunked[0].metadata}")
