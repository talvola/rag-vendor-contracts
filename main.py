#!/usr/bin/env python3
"""
RAG Pipeline for Vendor Contracts

This script orchestrates the full RAG pipeline:
1. Download documents from SharePoint (optional)
2. Ingest PDF documents
3. Chunk documents
4. Embed and store in MongoDB Atlas
5. Interactive Q&A with retrieval

Usage:
    python main.py --download     # Download from SharePoint first
    python main.py --ingest       # Ingest and embed documents
    python main.py --query "..."  # Run a single query
    python main.py --interactive  # Interactive Q&A mode
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from src.sharepoint import download_documents
from src.ingest import load_all_documents
from src.chunker import chunk_documents
from src.embedder import embed_and_store_documents, clear_collection, get_document_count
from src.retriever import retrieve_documents, retrieve_by_vendor, get_all_vendors, extract_vendor_from_query
from src.generator import generate_with_sources


def is_aggregation_query(question: str) -> bool:
    """Detect if a query is asking for aggregation/listing rather than semantic search."""
    question_lower = question.lower()
    aggregation_patterns = [
        "list all", "show all", "give me all", "what vendors",
        "which vendors", "how many vendors", "all vendors",
        "list vendors", "list the vendors", "vendor list"
    ]
    return any(pattern in question_lower for pattern in aggregation_patterns)


def list_vendors():
    """List all vendors in the collection."""
    print("\n" + "=" * 60)
    print("All Vendors in Collection")
    print("=" * 60)

    vendors = get_all_vendors()
    print(f"\nFound {len(vendors)} vendors:\n")

    for v in vendors:
        print(f"  • {v['vendor']}: {v['file_count']} files, {v['chunk_count']} chunks")

    return vendors


def download_phase():
    """Download documents from SharePoint."""
    print("\n" + "=" * 60)
    print("PHASE: Download Documents from SharePoint")
    print("=" * 60)

    stats = download_documents()
    return stats


def ingest_phase(clear_existing: bool = False):
    """Ingest, chunk, and embed documents."""
    print("\n" + "=" * 60)
    print("PHASE: Ingest and Embed Documents")
    print("=" * 60)

    if clear_existing:
        print("\nClearing existing documents...")
        clear_collection()

    # Load documents
    print("\nLoading PDF documents...")
    documents = load_all_documents()

    if not documents:
        print("No documents found to ingest.")
        return 0

    # Chunk documents
    print("\nChunking documents...")
    chunked_docs = chunk_documents(documents)

    # Embed and store
    print("\nEmbedding and storing documents...")
    stored = embed_and_store_documents(chunked_docs)

    print(f"\nIngestion complete. Total documents in collection: {get_document_count()}")
    return stored


def query(question: str) -> dict:
    """
    Run a single query through the RAG pipeline.

    Implements query routing:
    1. Aggregation queries → metadata query (list vendors)
    2. Vendor-specific queries → Metadata Filtered RAG (pre-filter by vendor)
    3. General queries → Naive RAG (semantic search across all vendors)
    """
    print("\n" + "=" * 60)
    print(f"Query: {question}")
    print("=" * 60)

    # Check if this is an aggregation query
    if is_aggregation_query(question):
        print("\n[ROUTING] Aggregation query → metadata lookup")
        vendors = get_all_vendors()

        answer = f"Based on the documents in the collection, there are {len(vendors)} vendors:\n\n"
        for v in vendors:
            answer += f"• {v['vendor']} ({v['file_count']} contract files)\n"

        return {
            'answer': answer,
            'sources': [{'vendor': 'System', 'filename': 'metadata query', 'page': 'N/A'}]
        }

    # Get list of known vendors for matching
    vendors = get_all_vendors()
    known_vendor_names = [v['vendor'] for v in vendors]

    # Check if query mentions a specific vendor
    detected_vendor, match_type = extract_vendor_from_query(question, known_vendor_names)

    if detected_vendor:
        # Metadata Filtered RAG: pre-filter by vendor
        print(f"\n[ROUTING] Vendor-specific query → Metadata Filtered RAG")
        print(f"  Detected vendor: {detected_vendor} ({match_type} match)")
        print(f"  Pre-filtering retrieval to only search {detected_vendor} documents...")
        docs = retrieve_by_vendor(question, detected_vendor)
        print(f"  Retrieved {len(docs)} documents from {detected_vendor}")
    else:
        # Naive RAG: semantic search across all vendors
        print("\n[ROUTING] General query → Naive RAG (all vendors)")
        docs = retrieve_documents(question)
        print(f"  Retrieved {len(docs)} documents")

    # Generate answer
    print("\nGenerating answer...")
    result = generate_with_sources(question, docs)

    return result


def interactive_mode():
    """Interactive Q&A mode."""
    print("\n" + "=" * 60)
    print("Interactive Q&A Mode")
    print("Type 'quit' or 'exit' to stop")
    print("=" * 60)

    while True:
        print("\n")
        question = input("Your question: ").strip()

        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not question:
            continue

        result = query(question)

        print("\n" + "-" * 40)
        print("Answer:")
        print(result['answer'])

        print("\nSources:")
        for source in result['sources']:
            print(f"  - {source['vendor']}: {source['filename']} (Page {source['page']})")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Pipeline for Vendor Contracts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py --download --ingest   # Full pipeline setup
    python main.py --query "What are the payment terms?"
    python main.py --interactive         # Interactive Q&A
        """
    )

    parser.add_argument('--download', action='store_true',
                        help='Download documents from SharePoint')
    parser.add_argument('--ingest', action='store_true',
                        help='Ingest and embed documents')
    parser.add_argument('--clear', action='store_true',
                        help='Clear existing documents before ingesting')
    parser.add_argument('--query', '-q', type=str,
                        help='Run a single query')
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='Start interactive Q&A mode')
    parser.add_argument('--status', action='store_true',
                        help='Show current document count')
    parser.add_argument('--list-vendors', action='store_true',
                        help='List all vendors in the collection')

    args = parser.parse_args()

    # If no arguments, show help
    if len(sys.argv) == 1:
        parser.print_help()
        return

    # Status check
    if args.status:
        count = get_document_count()
        print(f"Documents in collection: {count}")
        return

    # List vendors
    if args.list_vendors:
        list_vendors()
        return

    # Download phase
    if args.download:
        download_phase()

    # Ingest phase
    if args.ingest:
        ingest_phase(clear_existing=args.clear)

    # Query mode
    if args.query:
        result = query(args.query)
        print("\nAnswer:")
        print(result['answer'])
        print("\nSources:")
        for source in result['sources']:
            print(f"  - {source['vendor']}: {source['filename']} (Page {source['page']})")

    # Interactive mode
    if args.interactive:
        interactive_mode()


if __name__ == "__main__":
    main()
