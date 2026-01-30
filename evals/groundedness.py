#!/usr/bin/env python3
"""
Groundedness Evaluation for Jira Ticket RAG System

Measures whether LLM-generated answers are supported by the retrieved Jira ticket context.
Groundedness assesses if the answer is faithful to the source documents,
detecting hallucinations or unsupported claims.
"""

import os
import sys
import json
from typing import Dict, List
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from existing modules
from retrieval import get_vector_store, hybrid_search, load_documents_for_bm25
from generation import format_context_for_llm, generate_answer_from_context

# Load environment variables
load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Evaluation configuration
DEFAULT_K = 5
GENERATION_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o-mini"

# LLM-as-Judge prompt for groundedness assessment
GROUNDEDNESS_JUDGE_PROMPT = """You are a groundedness evaluator for a Jira ticket RAG system. Your task is to determine if the given answer is fully supported by the provided Jira ticket context.

An answer is GROUNDED if:
- Every claim and statement in the answer can be traced back to information in the Jira ticket context
- The answer does not include information that isn't present in the context
- The answer does not make assumptions or inferences beyond what the context supports
- All cited issue keys (e.g., PROJ-1454) are present in the context

An answer is NOT GROUNDED if:
- It contains claims not supported by the context (hallucinations)
- It adds information or details not present in the tickets
- It makes unsupported generalizations or conclusions
- It cites issue keys not present in the context

Context (Jira Tickets):
{context}

Question: {question}

Answer to evaluate:
{answer}

Evaluate the groundedness of this answer. First, briefly explain your reasoning (2-3 sentences), then provide your verdict.

Respond in this exact format:
REASONING: <your brief explanation>
VERDICT: <GROUNDED or NOT_GROUNDED>"""


# Test cases for groundedness evaluation
# CUSTOMIZE THESE for your specific Jira project and domain
TEST_CASES = [
    {
        "id": "authentication_work",
        "question": "What authentication work was completed?",
        "description": "General authentication features - should retrieve relevant tickets"
    },
    {
        "id": "specific_feature",
        "question": "How does the user session management work?",
        "description": "Specific technical implementation details"
    },
    {
        "id": "bug_fixes",
        "question": "What major bugs were fixed in the last sprint?",
        "description": "Bug fix history"
    },
    {
        "id": "api_development",
        "question": "What API endpoints were developed?",
        "description": "API development work"
    },
    {
        "id": "security_improvements",
        "question": "What security improvements were made?",
        "description": "Security-related work"
    },
    {
        "id": "technical_debt",
        "question": "What technical debt was addressed?",
        "description": "Refactoring and technical debt"
    },
    {
        "id": "integration_work",
        "question": "What third-party integrations were implemented?",
        "description": "Integration with external services"
    },
    {
        "id": "performance_optimization",
        "question": "What performance optimizations were done?",
        "description": "Performance improvements"
    },
]


def retrieve_documents(query: str, k: int = DEFAULT_K, vector_store=None, bm25_docs=None) -> List:
    """Retrieve top-k documents for a query using hybrid search."""
    documents = hybrid_search(query, k=k, vector_store=vector_store, bm25_docs=bm25_docs)
    return documents


def generate_answer(question: str, context: str) -> str:
    """Generate an answer using the RAG pipeline."""
    return generate_answer_from_context(
        question=question,
        context=context,
        model=GENERATION_MODEL,
        temperature=0.0
    )


def create_groundedness_judge():
    """Create the LLM judge for assessing groundedness."""
    prompt = ChatPromptTemplate.from_template(GROUNDEDNESS_JUDGE_PROMPT)

    llm = ChatOpenAI(
        model=JUDGE_MODEL,
        temperature=0.0,
        openai_api_key=OPENAI_API_KEY
    )

    chain = prompt | llm | StrOutputParser()
    return chain


def judge_groundedness(judge_chain, question: str, context: str, answer: str) -> Dict:
    """Use LLM to judge if an answer is grounded in the context."""
    response = judge_chain.invoke({
        "question": question,
        "context": context,
        "answer": answer
    })

    # Parse the response
    reasoning = ""
    is_grounded = False

    if "REASONING:" in response:
        reasoning_start = response.find("REASONING:") + len("REASONING:")
        reasoning_end = response.find("VERDICT:")
        if reasoning_end > reasoning_start:
            reasoning = response[reasoning_start:reasoning_end].strip()

    is_grounded = "VERDICT: GROUNDED" in response.upper() and "NOT_GROUNDED" not in response.upper()

    return {
        "is_grounded": is_grounded,
        "reasoning": reasoning,
        "raw_response": response
    }


def evaluate_groundedness(
    question: str,
    k: int = DEFAULT_K,
    verbose: bool = False,
    vector_store=None,
    bm25_docs=None
) -> Dict:
    """
    Evaluate groundedness for a single question.

    Returns dict with groundedness assessment and details.
    """
    # Step 1: Retrieve documents
    documents = retrieve_documents(question, k=k, vector_store=vector_store, bm25_docs=bm25_docs)

    if not documents:
        return {
            "question": question,
            "k": k,
            "retrieved": 0,
            "is_grounded": False,
            "reasoning": "No documents retrieved",
            "answer": "",
            "context": ""
        }

    # Step 2: Format context using existing function
    context = format_context_for_llm(documents)

    # Step 3: Generate answer
    answer = generate_answer(question, context)

    # Step 4: Judge groundedness
    judge = create_groundedness_judge()
    judgment = judge_groundedness(judge, question, context, answer)

    result = {
        "question": question,
        "k": k,
        "retrieved": len(documents),
        "is_grounded": judgment["is_grounded"],
        "reasoning": judgment["reasoning"],
        "answer": answer,
        "sources": list(dict.fromkeys([
            doc.metadata.get("issue_key", "Unknown")
            for doc in documents
        ]))
    }

    if verbose:
        result["context"] = context
        result["raw_judgment"] = judgment["raw_response"]

    return result


def run_evaluation(test_cases: List = None, k: int = DEFAULT_K, verbose: bool = False) -> Dict:
    """
    Run groundedness evaluation on all test cases.

    Returns aggregate results and per-question breakdown.
    """
    if test_cases is None:
        test_cases = TEST_CASES

    print("=" * 60)
    print("Jira Ticket RAG - Groundedness Evaluation")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  - k (documents retrieved): {k}")
    print(f"  - Generation model: {GENERATION_MODEL}")
    print(f"  - Judge model: {JUDGE_MODEL}")
    print(f"  - Test cases: {len(test_cases)}")
    print("\n" + "-" * 60)

    # Pre-load resources once for all test cases
    print("\n📚 Loading resources (vector store, BM25 documents)...")
    vector_store = get_vector_store()
    bm25_docs = load_documents_for_bm25()
    print("✓ Resources loaded\n")

    results = []
    grounded_count = 0

    for i, test_case in enumerate(test_cases, 1):
        question = test_case["question"]
        print(f"\n[{i}/{len(test_cases)}] {test_case['id']}")
        print(f"    Q: {question[:60]}...")

        result = evaluate_groundedness(
            question,
            k=k,
            verbose=verbose,
            vector_store=vector_store,
            bm25_docs=bm25_docs
        )
        result["test_id"] = test_case["id"]
        result["description"] = test_case.get("description", "")

        results.append(result)

        if result["is_grounded"]:
            grounded_count += 1
            print(f"    ✅ GROUNDED")
        else:
            print(f"    ❌ NOT GROUNDED")

        if result["reasoning"]:
            if verbose:
                print(f"    Reason: {result['reasoning']}...")
            else:
                print(f"    Reason: {result['reasoning'][:80]}")
        if verbose:
            print(f"    Answer: {result['answer']}")

        if result["sources"]:
            print(f"    Sources: {', '.join(result['sources'][:3])}")

    # Calculate aggregate metrics
    groundedness_rate = grounded_count / len(results) if results else 0

    summary = {
        "k": k,
        "num_test_cases": len(test_cases),
        "grounded_count": grounded_count,
        "not_grounded_count": len(results) - grounded_count,
        "groundedness_rate": groundedness_rate,
        "results": results
    }

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"\n📊 Aggregate Metrics:")
    print(f"   Groundedness Rate: {groundedness_rate:.2%}")
    print(f"   Grounded: {grounded_count} / {len(results)}")
    print(f"   Not Grounded: {len(results) - grounded_count} / {len(results)}")

    print(f"\n📋 Per-Query Breakdown:")
    for r in results:
        status = "✅" if r["is_grounded"] else "❌"
        print(f"   {status} {r['test_id']}: {r['question'][:50]}...")

    # Show any not grounded cases with reasoning
    not_grounded = [r for r in results if not r["is_grounded"]]
    if not_grounded:
        print(f"\n⚠️  Not Grounded Cases (potential hallucinations):")
        for r in not_grounded:
            print(f"\n   {r['test_id']}:")
            print(f"   Q: {r['question']}")
            print(f"   Reason: {r['reasoning']}")
            print(f"   Answer: {r['answer'][:100]}...")

    return summary


def main():
    """Run the groundedness evaluation."""
    # Validate environment
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    import argparse
    parser = argparse.ArgumentParser(description="Run groundedness evaluation on Jira Ticket RAG")
    parser.add_argument("-k", type=int, default=DEFAULT_K, help=f"Number of documents to retrieve (default: {DEFAULT_K})")
    parser.add_argument("-v", "--verbose", action="store_true", help="Include full context and judgments in output")
    parser.add_argument("--output", type=str, help="Save results to JSON file")
    parser.add_argument("--question", type=str, help="Evaluate a single custom question")

    args = parser.parse_args()

    try:
        if args.question:
            # Single question evaluation
            print(f"\nEvaluating groundedness for single question with k={args.k}")
            print("-" * 60)

            # Pre-load resources
            print("\n📚 Loading resources...")
            vector_store = get_vector_store()
            bm25_docs = load_documents_for_bm25()
            print("✓ Resources loaded\n")

            result = evaluate_groundedness(
                args.question,
                k=args.k,
                verbose=True,
                vector_store=vector_store,
                bm25_docs=bm25_docs
            )

            print(f"\nQuestion: {result['question']}")
            print(f"\nAnswer:\n{result['answer']}")
            print(f"\n{'✅ GROUNDED' if result['is_grounded'] else '❌ NOT GROUNDED'}")
            print(f"Reasoning: {result['reasoning']}")

            print(f"\nSources used:")
            for s in result["sources"]:
                print(f"  • {s}")

            if args.verbose and result.get("context"):
                print(f"\n" + "-" * 60)
                print("CONTEXT:")
                print(result["context"][:500] + "..." if len(result["context"]) > 500 else result["context"])
        else:
            # Full evaluation
            summary = run_evaluation(k=args.k, verbose=args.verbose)

            if args.output:
                with open(args.output, "w") as f:
                    json.dump(summary, f, indent=2)
                print(f"\n💾 Results saved to: {args.output}")

    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
