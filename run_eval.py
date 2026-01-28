#!/usr/bin/env python3
"""
Run precision evaluation for the RAG pipeline.

Usage:
    python run_eval.py                    # Run evaluation with default test set
    python run_eval.py --create-sample    # Create a sample test set
    python run_eval.py --top-k 10         # Evaluate with different top-k
    python run_eval.py --output results.json  # Save results to file
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from src.evaluator import run_evaluation, create_sample_test_set


def main():
    parser = argparse.ArgumentParser(
        description="Run precision evaluation for the RAG pipeline"
    )

    parser.add_argument('--create-sample', action='store_true',
                        help='Create a sample test set JSON file')
    parser.add_argument('--test-set', type=str,
                        help='Path to test set JSON file')
    parser.add_argument('--top-k', type=int, default=None,
                        help='Number of documents to retrieve (default: from config)')
    parser.add_argument('--output', '-o', type=str,
                        help='Save results to JSON file')

    args = parser.parse_args()

    # Create sample test set
    if args.create_sample:
        create_sample_test_set()
        return

    # Run evaluation
    test_set_path = Path(args.test_set) if args.test_set else None
    results = run_evaluation(test_set_path=test_set_path, top_k=args.top_k)

    # Add timestamp
    results['timestamp'] = datetime.now().isoformat()

    # Print results
    print("\n" + "=" * 60)
    print("PRECISION EVALUATION RESULTS")
    print("=" * 60)

    if 'error' in results:
        print(f"\nError: {results['error']}")
        print("\nTo create a sample test set, run:")
        print("  python run_eval.py --create-sample")
        return

    print(f"\nEvaluation Summary:")
    print(f"  Number of questions: {results['num_questions']}")
    print(f"  Top-K retrieval: {results['top_k']}")
    print(f"  Average Precision: {results['average_precision']:.4f} ({results['average_precision']*100:.1f}%)")

    print(f"\nDetailed Results:")
    print("-" * 60)

    for r in results['results']:
        print(f"\nQuestion: {r['question']}")
        print(f"  Precision: {r['precision']:.4f}")
        print(f"  Retrieved {len(r['retrieved'])} documents")
        print(f"  Relevant found: {len(r['relevant_retrieved'])}/{len(r['relevant_expected'])}")

        if r['relevant_retrieved']:
            print(f"  Matched: {', '.join(r['relevant_retrieved'][:3])}")

    # Save to file if requested
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
