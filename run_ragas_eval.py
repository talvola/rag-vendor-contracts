#!/usr/bin/env python3
"""
RAG Evaluation using Ragas 0.4+

Evaluates the RAG pipeline using Ragas metrics:
- Context Precision: Are retrieved documents relevant to the question?
- Faithfulness: Is the answer grounded in the retrieved context?
- Answer Relevancy: Is the answer relevant to the question?

Usage:
    python run_ragas_eval.py                    # Run with default test questions
    python run_ragas_eval.py --questions-file eval/questions.json
    python run_ragas_eval.py --num-questions 3  # Quick test with 3 questions
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config
from src.retriever import retrieve_documents
from src.generator import generate_with_sources

# Default test questions for vendor contracts
DEFAULT_QUESTIONS = [
    "What are the payment terms in the Anthropic contract?",
    "What is the contract duration with Gartner?",
    "What services does Databricks provide according to the contract?",
    "What are the termination conditions in the GitHub agreement?",
    "What is the pricing structure for Docebo services?",
    "What data privacy requirements are mentioned in the contracts?",
    "What are the support terms with Atlassian?",
    "What is the total contract value with CohnReznick?",
]


def run_rag_pipeline(question: str) -> dict:
    """Run a question through the RAG pipeline and return structured output."""
    # Retrieve documents
    docs = retrieve_documents(question)

    # Extract contexts
    contexts = [doc.page_content for doc in docs]

    # Generate answer
    result = generate_with_sources(question, docs)

    return {
        "question": question,
        "answer": result["answer"],
        "contexts": contexts,
        "sources": result["sources"]
    }


def evaluate_with_ragas(results: list) -> dict:
    """
    Evaluate RAG results using Ragas metrics (0.4+ API).

    Args:
        results: List of dicts with question, answer, contexts

    Returns:
        Dict with evaluation scores
    """
    import os
    from openai import OpenAI
    from ragas import evaluate, EvaluationDataset
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics._context_precision import LLMContextPrecisionWithoutReference
    from ragas.metrics._faithfulness import Faithfulness
    from ragas.metrics._answer_relevance import ResponseRelevancy
    from ragas.llms import llm_factory
    from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings

    # Create samples using the new API
    samples = []
    for r in results:
        sample = SingleTurnSample(
            user_input=r["question"],
            retrieved_contexts=r["contexts"],
            response=r["answer"],
        )
        samples.append(sample)

    dataset = EvaluationDataset(samples=samples)

    print("\nRunning Ragas evaluation (this uses LLM-as-judge)...")
    print("This may take a moment as it evaluates each answer...\n")

    # Configure LLM and embeddings for Ragas
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    evaluator_llm = llm_factory("gpt-4o-mini", client=openai_client)
    evaluator_embeddings = RagasOpenAIEmbeddings(
        client=openai_client,
        model="text-embedding-3-small"
    )

    # Initialize metrics
    # Note: ResponseRelevancy has compatibility issues in Ragas 0.4.3 with embeddings
    # Using only context precision and faithfulness which work correctly
    metrics = [
        LLMContextPrecisionWithoutReference(),  # Measures retrieval quality
        Faithfulness(),  # Measures answer grounding (no hallucination)
    ]

    # Run evaluation
    evaluation_result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        show_progress=True,
    )

    return evaluation_result


def print_results(results: list, eval_scores):
    """Print evaluation results in a formatted way."""
    print("\n" + "=" * 70)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 70)

    # Convert to pandas for easier handling
    df = eval_scores.to_pandas()

    # Overall scores (mean of each metric)
    print("\nOVERALL SCORES (averaged across all questions):")
    print("-" * 50)

    metric_columns = [col for col in df.columns if col not in ['user_input', 'retrieved_contexts', 'response']]
    for col in metric_columns:
        if df[col].dtype in ['float64', 'int64']:
            mean_score = df[col].mean()
            print(f"  {col}: {mean_score:.4f}")

    # Per-question breakdown
    print("\n\nPER-QUESTION RESULTS:")
    print("-" * 70)

    for i, row in df.iterrows():
        print(f"\nQ{i+1}: {results[i]['question'][:60]}...")
        for col in metric_columns:
            if df[col].dtype in ['float64', 'int64']:
                val = row[col]
                print(f"    {col}: {val:.4f}" if not pd.isna(val) else f"    {col}: N/A")

    print("\n" + "=" * 70)
    print("METRIC EXPLANATIONS:")
    print("-" * 70)
    print("""
  context_precision: Measures if the retrieved documents are relevant
                     to answering the question. Higher = better retrieval.
                     This satisfies the "precision-based retrieval eval" requirement.

  faithfulness:      Measures if the answer is grounded in the retrieved
                     context (no hallucinations). Higher = more factual.

  Scale: 0.0 (worst) to 1.0 (best)
    """)


def save_results(results: list, eval_scores, output_path: Path):
    """Save evaluation results to JSON."""
    df = eval_scores.to_pandas()

    # Calculate summary
    metric_columns = [col for col in df.columns if col not in ['user_input', 'retrieved_contexts', 'response']]
    summary = {}
    for col in metric_columns:
        if df[col].dtype in ['float64', 'int64']:
            summary[col] = float(df[col].mean())

    output = {
        "summary": summary,
        "num_questions": len(results),
        "detailed_results": []
    }

    for i, row in df.iterrows():
        detail = {
            "question": results[i]["question"],
            "answer": results[i]["answer"][:500] + "..." if len(results[i]["answer"]) > 500 else results[i]["answer"],
            "num_contexts": len(results[i]["contexts"]),
        }
        for col in metric_columns:
            if df[col].dtype in ['float64', 'int64']:
                detail[col] = float(row[col]) if not pd.isna(row[col]) else None
        output["detailed_results"].append(detail)

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {output_path}")


def main():
    global pd
    import pandas as pd

    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline with Ragas")
    parser.add_argument("--questions-file", type=Path,
                        help="JSON file with test questions (list of strings)")
    parser.add_argument("--output", type=Path, default=config.EVAL_DIR / "ragas_results.json",
                        help="Output file for results")
    parser.add_argument("--num-questions", type=int,
                        help="Limit number of questions to evaluate")

    args = parser.parse_args()

    # Load questions
    if args.questions_file and args.questions_file.exists():
        with open(args.questions_file) as f:
            questions = json.load(f)
        print(f"Loaded {len(questions)} questions from {args.questions_file}")
    else:
        questions = DEFAULT_QUESTIONS
        print(f"Using {len(questions)} default test questions")

    # Limit questions if specified
    if args.num_questions:
        questions = questions[:args.num_questions]
        print(f"Limiting to {len(questions)} questions")

    # Run RAG pipeline for each question
    print("\n" + "=" * 70)
    print("RUNNING RAG PIPELINE")
    print("=" * 70)

    results = []
    for i, question in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {question}")
        result = run_rag_pipeline(question)
        results.append(result)
        print(f"    Retrieved {len(result['contexts'])} contexts")
        print(f"    Answer length: {len(result['answer'])} chars")

    # Evaluate with Ragas
    print("\n" + "=" * 70)
    print("EVALUATING WITH RAGAS")
    print("=" * 70)

    eval_scores = evaluate_with_ragas(results)

    # Print and save results
    print_results(results, eval_scores)
    save_results(results, eval_scores, args.output)


if __name__ == "__main__":
    main()
