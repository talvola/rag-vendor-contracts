#!/usr/bin/env python3
"""
Chunking Experiment Script

Compare different chunking strategies and evaluate their impact on RAG quality.
This script:
1. Creates a separate ChromaDB collection for each chunking config
2. Ingests documents with different chunk sizes
3. Runs the same queries on each
4. Compares retrieval results and Ragas scores

Usage:
    python experiment_chunking.py --setup      # Set up both collections
    python experiment_chunking.py --compare    # Run comparison queries
    python experiment_chunking.py --evaluate   # Run Ragas evaluation on both
"""

import argparse
import json
import sys
import shutil
from pathlib import Path
from dataclasses import dataclass
from typing import List

sys.path.insert(0, str(Path(__file__).parent))

import config

# Define chunking configurations to test
CHUNKING_CONFIGS = {
    "large": {
        "name": "Large Chunks (Current)",
        "chunk_size": 1500,
        "chunk_overlap": 300,
        "collection_name": "vendor_contracts_large",
    },
    "small": {
        "name": "Small Chunks (Experiment)",
        "chunk_size": 800,
        "chunk_overlap": 200,
        "collection_name": "vendor_contracts_small",
    },
}

# Test questions for comparison
TEST_QUESTIONS = [
    "What are the payment terms in the Anthropic contract?",
    "What is the contract duration with Gartner?",
    "What is the pricing for Docebo services?",
    "What are the termination conditions?",
]


def setup_collection(config_key: str):
    """Set up a collection with specific chunking parameters."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    cfg = CHUNKING_CONFIGS[config_key]
    print(f"\n{'='*60}")
    print(f"Setting up: {cfg['name']}")
    print(f"  Chunk size: {cfg['chunk_size']}")
    print(f"  Overlap: {cfg['chunk_overlap']}")
    print(f"  Collection: {cfg['collection_name']}")
    print("=" * 60)

    # Create chunker with this config
    chunker = RecursiveCharacterTextSplitter(
        chunk_size=cfg['chunk_size'],
        chunk_overlap=cfg['chunk_overlap'],
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    # Load documents
    from src.ingest import load_all_documents
    print("\nLoading documents...")
    documents = load_all_documents()
    print(f"Loaded {len(documents)} documents")

    # Chunk documents
    print("\nChunking documents...")
    chunked_docs = chunker.split_documents(documents)

    # Add metadata
    for i, doc in enumerate(chunked_docs):
        doc.metadata["chunk_index"] = i
        doc.metadata["chunk_config"] = config_key
        doc.metadata["doc_id"] = f"{doc.metadata.get('vendor', 'unknown')}_{doc.metadata.get('filename', 'unknown')}_{i}"

    print(f"Created {len(chunked_docs)} chunks")
    print(f"Average chunk size: {sum(len(d.page_content) for d in chunked_docs) / len(chunked_docs):.0f} chars")

    # Create collection directory
    collection_dir = config.DATA_DIR / "chroma_experiments" / config_key
    if collection_dir.exists():
        shutil.rmtree(collection_dir)
    collection_dir.mkdir(parents=True, exist_ok=True)

    # Create vector store
    print(f"\nCreating vector store at {collection_dir}...")
    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY
    )

    vector_store = Chroma(
        collection_name=cfg['collection_name'],
        embedding_function=embeddings,
        persist_directory=str(collection_dir)
    )

    # Add documents in batches
    batch_size = 100
    for i in range(0, len(chunked_docs), batch_size):
        batch = chunked_docs[i:i + batch_size]
        vector_store.add_documents(batch)
        print(f"  Added batch {i // batch_size + 1} ({len(batch)} chunks)")

    print(f"\nCollection '{cfg['collection_name']}' created with {len(chunked_docs)} chunks")

    return {
        "config": config_key,
        "num_chunks": len(chunked_docs),
        "avg_chunk_size": sum(len(d.page_content) for d in chunked_docs) / len(chunked_docs)
    }


def get_vector_store(config_key: str):
    """Get a vector store for a specific config."""
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    cfg = CHUNKING_CONFIGS[config_key]
    collection_dir = config.DATA_DIR / "chroma_experiments" / config_key

    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY
    )

    return Chroma(
        collection_name=cfg['collection_name'],
        embedding_function=embeddings,
        persist_directory=str(collection_dir)
    )


def compare_retrieval(question: str):
    """Compare retrieval results for a question across configs."""
    print(f"\nQuery: {question}")
    print("-" * 60)

    results = {}
    for config_key in CHUNKING_CONFIGS:
        cfg = CHUNKING_CONFIGS[config_key]
        try:
            store = get_vector_store(config_key)
            docs = store.similarity_search_with_score(question, k=config.TOP_K)

            results[config_key] = {
                "config_name": cfg["name"],
                "docs": docs,
                "vendors": [d[0].metadata.get("vendor") for d in docs],
                "avg_score": sum(d[1] for d in docs) / len(docs) if docs else 0,
            }

            print(f"\n{cfg['name']}:")
            print(f"  Avg similarity score: {results[config_key]['avg_score']:.4f}")
            print(f"  Vendors retrieved: {', '.join(set(results[config_key]['vendors']))}")
            for doc, score in docs[:2]:
                print(f"    [{score:.3f}] {doc.page_content[:80]}...")

        except Exception as e:
            print(f"\n{cfg['name']}: Error - {e}")
            results[config_key] = None

    return results


def run_ragas_on_config(config_key: str, questions: List[str]):
    """Run Ragas evaluation on a specific config."""
    import os
    from openai import OpenAI
    from ragas import evaluate, EvaluationDataset
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics._context_precision import LLMContextPrecisionWithoutReference
    from ragas.metrics._faithfulness import Faithfulness
    from ragas.llms import llm_factory
    from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings

    from src.generator import generate_with_sources

    cfg = CHUNKING_CONFIGS[config_key]
    print(f"\n{'='*60}")
    print(f"Evaluating: {cfg['name']}")
    print("=" * 60)

    store = get_vector_store(config_key)

    # Run pipeline for each question
    samples = []
    for q in questions:
        docs = store.similarity_search(q, k=config.TOP_K)
        contexts = [doc.page_content for doc in docs]
        result = generate_with_sources(q, docs)

        samples.append(SingleTurnSample(
            user_input=q,
            retrieved_contexts=contexts,
            response=result["answer"],
        ))
        print(f"  Processed: {q[:50]}...")

    dataset = EvaluationDataset(samples=samples)

    # Configure Ragas
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    evaluator_llm = llm_factory("gpt-4o-mini", client=openai_client)
    evaluator_embeddings = RagasOpenAIEmbeddings(
        client=openai_client,
        model="text-embedding-3-small"
    )

    metrics = [
        LLMContextPrecisionWithoutReference(),
        Faithfulness(),
    ]

    print("\nRunning Ragas evaluation...")
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        show_progress=True,
    )

    df = result.to_pandas()
    return {
        "config": config_key,
        "config_name": cfg["name"],
        "context_precision": df["llm_context_precision_without_reference"].mean(),
        "faithfulness": df["faithfulness"].mean(),
    }


def main():
    parser = argparse.ArgumentParser(description="Chunking Experiment")
    parser.add_argument("--setup", action="store_true", help="Set up all experiment collections")
    parser.add_argument("--setup-small", action="store_true", help="Set up only small chunks collection")
    parser.add_argument("--compare", action="store_true", help="Compare retrieval results")
    parser.add_argument("--evaluate", action="store_true", help="Run Ragas evaluation on both configs")

    args = parser.parse_args()

    if args.setup:
        results = {}
        for config_key in CHUNKING_CONFIGS:
            results[config_key] = setup_collection(config_key)

        print("\n" + "=" * 60)
        print("SETUP COMPLETE")
        print("=" * 60)
        for key, res in results.items():
            print(f"\n{CHUNKING_CONFIGS[key]['name']}:")
            print(f"  Chunks: {res['num_chunks']}")
            print(f"  Avg size: {res['avg_chunk_size']:.0f} chars")

    elif args.setup_small:
        setup_collection("small")

    elif args.compare:
        print("\n" + "=" * 60)
        print("RETRIEVAL COMPARISON")
        print("=" * 60)

        for question in TEST_QUESTIONS:
            compare_retrieval(question)

    elif args.evaluate:
        print("\n" + "=" * 60)
        print("RAGAS EVALUATION COMPARISON")
        print("=" * 60)

        results = {}
        for config_key in CHUNKING_CONFIGS:
            try:
                results[config_key] = run_ragas_on_config(config_key, TEST_QUESTIONS)
            except Exception as e:
                print(f"Error evaluating {config_key}: {e}")

        # Print comparison
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS COMPARISON")
        print("=" * 60)
        print(f"\n{'Config':<30} {'Context Precision':<20} {'Faithfulness':<15}")
        print("-" * 65)

        for key, res in results.items():
            if res:
                print(f"{res['config_name']:<30} {res['context_precision']:.4f}{'':<14} {res['faithfulness']:.4f}")

        # Save results
        output_path = config.EVAL_DIR / "chunking_experiment_results.json"
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")

    else:
        parser.print_help()
        print("\nExperiment configs:")
        for key, cfg in CHUNKING_CONFIGS.items():
            print(f"  {key}: {cfg['name']} - size={cfg['chunk_size']}, overlap={cfg['chunk_overlap']}")


if __name__ == "__main__":
    main()
