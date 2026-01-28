"""Precision evaluation for the RAG retrieval system."""

import json
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

import config
from src.retriever import Retriever


@dataclass
class EvalQuestion:
    """A question with known relevant document IDs for evaluation."""
    question: str
    relevant_doc_ids: List[str]


@dataclass
class EvalResult:
    """Result of evaluating a single question."""
    question: str
    precision: float
    retrieved_doc_ids: List[str]
    relevant_retrieved: List[str]
    relevant_expected: List[str]


def load_test_set(test_set_path: Optional[Path] = None) -> List[EvalQuestion]:
    """
    Load the evaluation test set from JSON.

    Args:
        test_set_path: Path to the test set JSON file

    Returns:
        List of EvalQuestion objects
    """
    test_set_path = test_set_path or (config.EVAL_DIR / "test_set.json")

    if not test_set_path.exists():
        print(f"Test set not found at {test_set_path}")
        return []

    with open(test_set_path, 'r') as f:
        data = json.load(f)

    return [
        EvalQuestion(
            question=item['question'],
            relevant_doc_ids=item['relevant_doc_ids']
        )
        for item in data
    ]


def calculate_precision(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """
    Calculate precision for a single retrieval.

    Precision = (number of relevant documents retrieved) / (total documents retrieved)

    Args:
        retrieved_ids: IDs of retrieved documents
        relevant_ids: IDs of actually relevant documents

    Returns:
        Precision score (0.0 to 1.0)
    """
    if not retrieved_ids:
        return 0.0

    relevant_retrieved = set(retrieved_ids) & set(relevant_ids)
    return len(relevant_retrieved) / len(retrieved_ids)


def evaluate_question(question: EvalQuestion, retriever: Retriever) -> EvalResult:
    """
    Evaluate retrieval precision for a single question.

    Args:
        question: The evaluation question
        retriever: The retriever to evaluate

    Returns:
        EvalResult with precision and details
    """
    # Retrieve documents
    documents = retriever.retrieve(question.question)

    # Extract document IDs
    retrieved_ids = [
        doc.metadata.get('doc_id', '')
        for doc in documents
    ]

    # Calculate precision
    precision = calculate_precision(retrieved_ids, question.relevant_doc_ids)

    # Find which relevant docs were actually retrieved
    relevant_retrieved = list(set(retrieved_ids) & set(question.relevant_doc_ids))

    return EvalResult(
        question=question.question,
        precision=precision,
        retrieved_doc_ids=retrieved_ids,
        relevant_retrieved=relevant_retrieved,
        relevant_expected=question.relevant_doc_ids
    )


def run_evaluation(test_set_path: Optional[Path] = None, top_k: int = None) -> Dict:
    """
    Run the full precision evaluation.

    Args:
        test_set_path: Path to the test set JSON
        top_k: Number of documents to retrieve per question

    Returns:
        Dict with evaluation metrics and detailed results
    """
    # Load test set
    test_questions = load_test_set(test_set_path)

    if not test_questions:
        return {
            "error": "No test questions found",
            "average_precision": 0.0,
            "results": []
        }

    # Initialize retriever
    retriever = Retriever(top_k=top_k)

    # Evaluate each question
    results = []
    total_precision = 0.0

    for q in test_questions:
        result = evaluate_question(q, retriever)
        results.append({
            "question": result.question,
            "precision": result.precision,
            "retrieved": result.retrieved_doc_ids,
            "relevant_retrieved": result.relevant_retrieved,
            "relevant_expected": result.relevant_expected
        })
        total_precision += result.precision

    # Calculate average precision
    average_precision = total_precision / len(test_questions) if test_questions else 0.0

    return {
        "num_questions": len(test_questions),
        "top_k": retriever.top_k,
        "average_precision": average_precision,
        "results": results
    }


def create_sample_test_set(output_path: Optional[Path] = None):
    """
    Create a sample test set JSON file.

    This should be customized with actual questions and relevant document IDs
    based on your vendor contracts.
    """
    output_path = output_path or (config.EVAL_DIR / "test_set.json")

    sample_test_set = [
        {
            "question": "What are the payment terms?",
            "relevant_doc_ids": ["vendor1_contract.pdf_0_0", "vendor2_agreement.pdf_1_0"]
        },
        {
            "question": "What is the termination clause?",
            "relevant_doc_ids": ["vendor1_contract.pdf_2_0", "vendor3_terms.pdf_0_0"]
        },
        {
            "question": "What are the data privacy requirements?",
            "relevant_doc_ids": ["vendor2_agreement.pdf_3_0", "vendor3_terms.pdf_1_0"]
        }
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(sample_test_set, f, indent=2)

    print(f"Created sample test set at {output_path}")
    print("Note: Update this file with actual questions and relevant doc IDs for your contracts.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--create-sample":
        create_sample_test_set()
    else:
        # Run evaluation
        results = run_evaluation()

        print(f"\n{'='*50}")
        print("PRECISION EVALUATION RESULTS")
        print(f"{'='*50}")
        print(f"Number of questions: {results['num_questions']}")
        print(f"Top-K: {results['top_k']}")
        print(f"Average Precision: {results['average_precision']:.4f}")
        print(f"\nDetailed Results:")

        for r in results['results']:
            print(f"\n  Question: {r['question']}")
            print(f"  Precision: {r['precision']:.4f}")
            print(f"  Retrieved: {len(r['retrieved'])} docs")
            print(f"  Relevant found: {len(r['relevant_retrieved'])}/{len(r['relevant_expected'])}")
