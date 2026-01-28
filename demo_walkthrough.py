#!/usr/bin/env python3
"""
RAG Pipeline Video Walkthrough Demo Script

This script demonstrates the full RAG pipeline for the Catalyst 3 assignment.
Run sections individually or all at once for the video walkthrough.

Usage:
    python demo_walkthrough.py --all          # Run full demo
    python demo_walkthrough.py --section 1    # Run specific section (1-5)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config


def section_header(num: int, title: str):
    """Print a section header for the video."""
    print("\n")
    print("=" * 70)
    print(f"  SECTION {num}: {title}")
    print("=" * 70)
    input("\n[Press Enter to continue...]\n")


def section_1_overview():
    """Section 1: Project Overview and Architecture"""
    section_header(1, "PROJECT OVERVIEW & ARCHITECTURE")

    print("""
    RAG PIPELINE FOR VENDOR CONTRACTS
    ==================================

    This implementation combines TWO RAG patterns:

    • Naive RAG:              For general questions across all vendors
    • Metadata Filtered RAG:  For vendor-specific questions (pre-filter)

    Tech Stack:
    • Framework:    LangChain
    • Vector Store: ChromaDB (local)
    • Embeddings:   OpenAI text-embedding-3-small
    • LLM:          Claude (Anthropic) for generation
    • Data Source:  SharePoint (vendor contracts)

    Pipeline Architecture:
    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
    │ SharePoint  │───▶│   Ingest    │───▶│   Chunk     │
    │  (PDFs)     │    │  (PyPDF)    │    │ (800 char)  │
    └─────────────┘    └─────────────┘    └─────────────┘
                                                 │
                                                 ▼
                       ┌─────────────────────────────────────┐
                       │          QUERY ROUTER               │
                       │  ┌─────────────────────────────┐    │
                       │  │ Vendor mentioned? → Filter  │    │
                       │  │ General query? → All docs   │    │
                       │  └─────────────────────────────┘    │
                       └─────────────────────────────────────┘
                                                 │
                                                 ▼
    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
    │   Answer    │◀───│  Retrieve   │◀───│   Embed     │
    │  (Claude)   │    │  (Top-5)    │    │  (OpenAI)   │
    └─────────────┘    └─────────────┘    └─────────────┘
    """)

    print(f"\nConfiguration:")
    print(f"  • Chunk size:    {config.CHUNK_SIZE} characters")
    print(f"  • Chunk overlap: {config.CHUNK_OVERLAP} characters")
    print(f"  • Top-K:         {config.TOP_K} documents")
    print(f"  • Embedding:     {config.EMBEDDING_MODEL}")
    print(f"  • LLM:           {config.LLM_MODEL}")


def section_2_data():
    """Section 2: Data Source and Ingestion"""
    section_header(2, "DATA SOURCE & INGESTION")

    from src.embedder import get_document_count
    from src.retriever import get_all_vendors

    print("Data Source: SharePoint")
    print(f"  • Site: {config.SHAREPOINT_SITE}")
    print(f"  • Path: {config.SHAREPOINT_FOLDER_PATH}")

    print("\nDocuments are downloaded using Microsoft Graph SDK")
    print("and sorted by modification date (most recent first).")

    # Show current data stats
    print("\n" + "-" * 50)
    print("CURRENT COLLECTION STATUS:")
    print("-" * 50)

    count = get_document_count()
    vendors = get_all_vendors()

    print(f"\n  Total chunks in vector store: {count}")
    print(f"  Total vendors: {len(vendors)}")

    # Show sample vendors
    print("\n  Sample vendors (first 10):")
    for v in vendors[:10]:
        print(f"    • {v['vendor']}: {v['file_count']} files, {v['chunk_count']} chunks")

    if len(vendors) > 10:
        print(f"    ... and {len(vendors) - 10} more")


def section_3_chunking():
    """Section 3: Chunking Strategy"""
    section_header(3, "CHUNKING STRATEGY")

    print(f"""
    Chunking Strategy: RecursiveCharacterTextSplitter
    ==================================================

    Current Parameters (optimized via A/B testing):
      • chunk_size:    {config.CHUNK_SIZE} characters
      • chunk_overlap: {config.CHUNK_OVERLAP} characters (25% overlap)
      • separators:    ["\\n\\n", "\\n", ". ", " ", ""]

    How it works:
    1. First tries to split on paragraph breaks (\\n\\n)
    2. If chunks still too large, splits on line breaks (\\n)
    3. Then sentence boundaries (. )
    4. Then word boundaries ( )
    5. Finally character-by-character if needed

    This preserves semantic units (paragraphs, sentences) as much as possible.

    Note: These parameters were optimized through experimentation.
    See Section 7 for the A/B testing process and results.
    """)

    # Show a sample chunk
    from src.embedder import get_chroma_store
    store = get_chroma_store()
    results = store._collection.get(limit=1, include=["documents", "metadatas"])

    if results["documents"]:
        print("-" * 50)
        print("SAMPLE CHUNK:")
        print("-" * 50)
        doc = results["documents"][0]
        meta = results["metadatas"][0]
        print(f"\nVendor: {meta.get('vendor')}")
        print(f"File: {meta.get('filename')}")
        print(f"Page: {meta.get('page')}")
        print(f"Length: {len(doc)} characters")
        print(f"\nContent preview (first 500 chars):")
        print("-" * 40)
        print(doc[:500] + "..." if len(doc) > 500 else doc)


def section_4_retrieval():
    """Section 4: Retrieval Demo"""
    section_header(4, "RETRIEVAL & GENERATION")

    from src.retriever import retrieve_with_scores
    from src.generator import generate_with_sources

    test_queries = [
        "What are the payment terms in the Anthropic contract?",
        "What is the contract value with Gartner?",
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"DEMO QUERY {i}: {query}")
        print("=" * 60)

        # Retrieval
        print("\n[RETRIEVAL PHASE]")
        results = retrieve_with_scores(query)
        print(f"Retrieved {len(results)} documents:\n")

        for doc, score in results[:3]:  # Show top 3
            print(f"  Score: {score:.4f}")
            print(f"  Vendor: {doc.metadata.get('vendor')}")
            print(f"  File: {doc.metadata.get('filename')}")
            print(f"  Preview: {doc.page_content[:100]}...")
            print()

        # Generation
        print("[GENERATION PHASE]")
        docs = [doc for doc, _ in results]
        result = generate_with_sources(query, docs)

        print("\nAnswer:")
        print("-" * 40)
        print(result['answer'])
        print("-" * 40)
        print("\nSources:")
        for src in result['sources']:
            print(f"  • {src['vendor']}: {src['filename']} (Page {src['page']})")

        if i < len(test_queries):
            input("\n[Press Enter for next query...]\n")


def section_5_evaluation():
    """Section 5: Evaluation Metrics using Ragas"""
    section_header(5, "EVALUATION: RAGAS (LLM-as-Judge)")

    print("""
    Evaluation Strategy: Ragas - Automated RAG Evaluation
    ======================================================

    Ragas uses LLM-as-Judge to automatically evaluate RAG quality.
    No manual labeling required!

    Metrics Used:
    ┌────────────────────┬─────────────────────────────────────────┐
    │ Context Precision  │ Are retrieved docs relevant to the      │
    │                    │ question? (Measures retrieval quality)  │
    ├────────────────────┼─────────────────────────────────────────┤
    │ Faithfulness       │ Is the answer grounded in the context?  │
    │                    │ (Detects hallucinations)                │
    └────────────────────┴─────────────────────────────────────────┘

    TERMINOLOGY MAPPING (Gauntlet RAG Cookbook → Ragas):
    ┌─────────────────────┬─────────────────────┬─────────────────────┐
    │ Cookbook Term       │ Ragas Term          │ What It Measures    │
    ├─────────────────────┼─────────────────────┼─────────────────────┤
    │ Precision           │ Context Precision   │ Retrieval quality   │
    │ Groundedness        │ Faithfulness        │ No hallucinations   │
    └─────────────────────┴─────────────────────┴─────────────────────┘

    How it works:
    1. Run questions through the RAG pipeline
    2. Collect: question, retrieved contexts, generated answer
    3. GPT-4o-mini evaluates each answer automatically
    4. Returns scores from 0.0 (worst) to 1.0 (best)
    """)

    # Show sample evaluation results if they exist
    import json
    results_path = config.EVAL_DIR / "ragas_results.json"

    if results_path.exists():
        print("-" * 50)
        print("LATEST EVALUATION RESULTS:")
        print("-" * 50)

        with open(results_path) as f:
            results = json.load(f)

        print(f"\n  Questions evaluated: {results['num_questions']}")
        print(f"\n  Overall Scores:")
        for metric, score in results['summary'].items():
            if score is not None:
                print(f"    • {metric}: {score:.4f}")

        print("\n  Interpretation:")
        cp = results['summary'].get('llm_context_precision_without_reference', 0)
        faith = results['summary'].get('faithfulness', 0)

        if cp >= 0.8:
            print("    ✓ Context Precision is HIGH - retrieval is working well")
        else:
            print("    ⚠ Context Precision could be improved")

        if faith >= 0.7:
            print("    ✓ Faithfulness is GOOD - answers are grounded in context")
        else:
            print("    ⚠ Faithfulness is moderate - some claims may not be in context")
    else:
        print("-" * 50)
        print("To run evaluation:")
        print("-" * 50)
        print("\n  python run_ragas_eval.py --num-questions 5")
        print("\n  Results saved to: eval/ragas_results.json")


def section_6_query_routing():
    """Section 6: Smart Query Routing (Naive RAG + Metadata Filtered RAG)"""
    section_header(6, "QUERY ROUTING: NAIVE vs METADATA FILTERED RAG")

    print("""
    Smart Query Routing
    ===================

    The pipeline automatically detects query type and routes appropriately:

    ┌─────────────────────┬─────────────────────────────────────────────┐
    │ Query Type          │ Routing Strategy                            │
    ├─────────────────────┼─────────────────────────────────────────────┤
    │ Aggregation         │ Metadata lookup (no vector search)          │
    │ "List all vendors"  │ → Direct query on collection metadata       │
    ├─────────────────────┼─────────────────────────────────────────────┤
    │ Vendor-Specific     │ METADATA FILTERED RAG                       │
    │ "Anthropic terms?"  │ → Pre-filter to vendor → Then vector search │
    ├─────────────────────┼─────────────────────────────────────────────┤
    │ General             │ NAIVE RAG                                   │
    │ "What are typical   │ → Vector search across ALL documents        │
    │  termination terms?"│                                             │
    └─────────────────────┴─────────────────────────────────────────────┘

    WHY METADATA FILTERING HELPS:
    • Vendor-specific queries should only search that vendor's docs
    • Without filtering, "Anthropic payment terms" might retrieve
      semantically similar text from OTHER vendors
    • Pre-filtering guarantees relevance to the target vendor
    """)

    from src.retriever import get_all_vendors, retrieve_by_vendor, retrieve_documents, extract_vendor_from_query

    vendors = get_all_vendors()
    known_vendor_names = [v['vendor'] for v in vendors]

    # Demo 1: Aggregation
    print("-" * 60)
    print("DEMO 1: Aggregation Query")
    print("-" * 60)
    print("\nQuery: 'List all vendors'")
    print("→ Routing: Metadata lookup (no vector search needed)")
    print(f"→ Result: {len(vendors)} vendors found")
    print(f"\n  Sample: {', '.join(known_vendor_names[:5])}...")

    input("\n[Press Enter for vendor-specific demo...]\n")

    # Demo 2: Vendor-specific (Metadata Filtered RAG)
    print("-" * 60)
    print("DEMO 2: Vendor-Specific Query (Metadata Filtered RAG)")
    print("-" * 60)
    vendor_query = "What are the payment terms in the Anthropic contract?"
    print(f"\nQuery: '{vendor_query}'")

    detected_vendor, match_type = extract_vendor_from_query(vendor_query, known_vendor_names)
    print(f"→ Vendor detected: {detected_vendor} ({match_type} match)")
    print(f"→ Routing: Pre-filter to {detected_vendor} → Then vector search")

    filtered_docs = retrieve_by_vendor(vendor_query, detected_vendor)
    print(f"→ Retrieved {len(filtered_docs)} documents (ALL from {detected_vendor}):")
    for doc in filtered_docs[:3]:
        print(f"    • {doc.metadata.get('vendor')}: {doc.metadata.get('filename')}")

    input("\n[Press Enter for general query demo...]\n")

    # Demo 3: General query (Naive RAG)
    print("-" * 60)
    print("DEMO 3: General Query (Naive RAG)")
    print("-" * 60)
    general_query = "What are typical termination conditions?"
    print(f"\nQuery: '{general_query}'")

    detected_vendor, _ = extract_vendor_from_query(general_query, known_vendor_names)
    print(f"→ Vendor detected: {detected_vendor}")
    print("→ Routing: Naive RAG (search ALL vendors)")

    general_docs = retrieve_documents(general_query)
    vendors_found = set(doc.metadata.get('vendor') for doc in general_docs)
    print(f"→ Retrieved {len(general_docs)} documents from {len(vendors_found)} different vendors:")
    for vendor in list(vendors_found)[:5]:
        print(f"    • {vendor}")


def section_7_experiment():
    """Section 7: Chunking Experiment and Optimization"""
    section_header(7, "CHUNKING EXPERIMENT (A/B TESTING)")

    print("""
    Hyperparameter Optimization: Chunk Size A/B Test
    =================================================

    We experimented with different chunking strategies to optimize
    RAG quality. This demonstrates a data-driven approach to tuning.

    EXPERIMENT SETUP:
    ┌─────────────────┬────────────────┬────────────────┐
    │ Configuration   │ Chunk Size     │ Overlap        │
    ├─────────────────┼────────────────┼────────────────┤
    │ Large (Control) │ 1500 chars     │ 300 chars      │
    │ Small (Test)    │ 800 chars      │ 200 chars      │
    └─────────────────┴────────────────┴────────────────┘

    METHODOLOGY:
    1. Created separate ChromaDB collections for each config
    2. Ingested the same 84 PDFs with different chunk sizes
    3. Ran identical test queries on both collections
    4. Evaluated with Ragas (Context Precision + Faithfulness)
    """)

    # Load and display experiment results
    import json
    results_path = config.EVAL_DIR / "chunking_experiment_results.json"

    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)

        print("-" * 60)
        print("EXPERIMENT RESULTS:")
        print("-" * 60)

        print("""
    ┌─────────────────────────┬───────────────────┬──────────────┐
    │ Configuration           │ Context Precision │ Faithfulness │
    ├─────────────────────────┼───────────────────┼──────────────┤""")

        for key in ["large", "small"]:
            if key in results:
                r = results[key]
                cp = r.get("context_precision", 0)
                faith = r.get("faithfulness", 0)
                name = r.get("config_name", key)
                print(f"    │ {name:<23} │ {cp:.4f}            │ {faith:.4f}       │")

        print("""    └─────────────────────────┴───────────────────┴──────────────┘
        """)

        print("""
    KEY FINDINGS:
    -------------
    • Context Precision: Both configs perform excellently (~98%)
      → Retrieval finds relevant documents in both cases

    • Faithfulness: SIGNIFICANT difference!
      → Small chunks: 91.8% - answers well-grounded in context
      → Large chunks: 55.8% - many claims not supported by context

    WHY SMALL CHUNKS WIN:
    • More focused context = less noise for the LLM
    • Large chunks may include extraneous text that dilutes relevance
    • LLM can more easily ground answers in concise, relevant passages

    DECISION: Adopted small chunks (800/200) as the production config.
        """)
    else:
        print("-" * 50)
        print("To run the chunking experiment:")
        print("-" * 50)
        print("""
    # Set up both collections:
    python experiment_chunking.py --setup

    # Compare retrieval results:
    python experiment_chunking.py --compare

    # Run Ragas evaluation on both:
    python experiment_chunking.py --evaluate

    Results saved to: eval/chunking_experiment_results.json
        """)


def run_all():
    """Run all sections."""
    print("\n" + "=" * 70)
    print("  RAG PIPELINE VIDEO WALKTHROUGH")
    print("  Catalyst 3 Assignment - Vendor Contracts")
    print("=" * 70)

    section_1_overview()
    section_2_data()
    section_3_chunking()
    section_4_retrieval()
    section_5_evaluation()
    section_6_query_routing()
    section_7_experiment()

    print("\n" + "=" * 70)
    print("  END OF WALKTHROUGH")
    print("=" * 70)
    print("\nKey Takeaways:")
    print("  ✓ TWO RAG patterns: Naive RAG + Metadata Filtered RAG")
    print("  ✓ Smart query routing based on vendor detection")
    print("  ✓ ChromaDB for local, secure vector storage")
    print("  ✓ SharePoint integration via Microsoft Graph SDK")
    print("  ✓ Claude (Anthropic) for grounded answer generation")
    print("  ✓ Ragas evaluation (LLM-as-Judge) for retrieval & answer quality")
    print("  ✓ Data-driven optimization via A/B testing chunk sizes")
    print()


def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline Video Walkthrough")
    parser.add_argument('--all', action='store_true', help='Run full demo')
    parser.add_argument('--section', type=int, choices=[1, 2, 3, 4, 5, 6, 7],
                        help='Run specific section')
    parser.add_argument('--no-pause', action='store_true',
                        help='Skip pause prompts (for testing)')

    args = parser.parse_args()

    # Override input() if no-pause flag
    if args.no_pause:
        import builtins
        builtins.input = lambda x: print(x)

    if args.all:
        run_all()
    elif args.section:
        sections = {
            1: section_1_overview,
            2: section_2_data,
            3: section_3_chunking,
            4: section_4_retrieval,
            5: section_5_evaluation,
            6: section_6_query_routing,
            7: section_7_experiment,
        }
        sections[args.section]()
    else:
        parser.print_help()
        print("\nSections:")
        print("  1: Project Overview & Architecture")
        print("  2: Data Source & Ingestion")
        print("  3: Chunking Strategy")
        print("  4: Retrieval & Generation Demo")
        print("  5: Ragas Evaluation (LLM-as-Judge)")
        print("  6: Query Routing (Naive + Metadata Filtered RAG)")
        print("  7: Chunking Experiment (A/B Testing)")


if __name__ == "__main__":
    main()
