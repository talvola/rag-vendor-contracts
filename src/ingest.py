"""Document ingestion for PDF files using LangChain."""

from pathlib import Path
from typing import List, Optional
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

import config


def load_pdf(file_path: Path, vendor_name: Optional[str] = None) -> List[Document]:
    """
    Load a PDF file and return documents with metadata.

    Args:
        file_path: Path to the PDF file
        vendor_name: Optional vendor name to add to metadata

    Returns:
        List of Document objects with page content and metadata
    """
    loader = PyPDFLoader(str(file_path))
    documents = loader.load()

    # Enhance metadata
    for doc in documents:
        doc.metadata["source"] = str(file_path)
        doc.metadata["filename"] = file_path.name
        doc.metadata["vendor"] = vendor_name or file_path.parent.name
        doc.metadata["file_type"] = "pdf"

    return documents


def load_all_documents(documents_dir: Optional[Path] = None) -> List[Document]:
    """
    Load all PDF documents from the documents directory.

    Args:
        documents_dir: Directory containing vendor subdirectories with PDFs

    Returns:
        List of all Document objects
    """
    documents_dir = documents_dir or config.DOCUMENTS_DIR
    all_documents = []

    if not documents_dir.exists():
        print(f"Documents directory does not exist: {documents_dir}")
        return all_documents

    # Iterate through vendor directories
    for vendor_dir in documents_dir.iterdir():
        if not vendor_dir.is_dir():
            continue

        vendor_name = vendor_dir.name
        print(f"Loading documents for vendor: {vendor_name}")

        # Load all PDFs in vendor directory
        for pdf_file in vendor_dir.glob("*.pdf"):
            try:
                docs = load_pdf(pdf_file, vendor_name)
                all_documents.extend(docs)
                print(f"  Loaded: {pdf_file.name} ({len(docs)} pages)")
            except Exception as e:
                print(f"  Error loading {pdf_file.name}: {e}")

    print(f"\nTotal documents loaded: {len(all_documents)}")
    return all_documents


if __name__ == "__main__":
    # Test document loading
    documents = load_all_documents()
    for doc in documents[:3]:
        print(f"\n{'='*50}")
        print(f"Vendor: {doc.metadata.get('vendor')}")
        print(f"File: {doc.metadata.get('filename')}")
        print(f"Page: {doc.metadata.get('page')}")
        print(f"Content preview: {doc.page_content[:200]}...")
