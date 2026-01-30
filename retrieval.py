#!/usr/bin/env python3
"""
Hybrid Search Retrieval Script for Jira Ticket Embeddings

Combines BM25 (keyword/lexical search) with vector search (semantic search)
using Reciprocal Rank Fusion (RRF) for improved retrieval accuracy.

Features:
- BM25 search: Excellent for exact term matches (e.g., "PROJ-123", "OAuth")
- Vector search: Excellent for conceptual queries (e.g., "How do we secure sessions?")
- Hybrid search: Combines both approaches using RRF
- Comparison mode: See results from all three methods side-by-side
"""

import os
import sys
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

import certifi
from dotenv import load_dotenv
from pymongo import MongoClient
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_community.retrievers import BM25Retriever

# Configuration Constants (adapted from ingestion.py)
DB_NAME = "product_history"
COLLECTION_NAME = "jira_ticket_embeddings"
INDEX_NAME = "vector_index"
EMBEDDING_MODEL = "text-embedding-3-small"


def get_mongo_client() -> MongoClient:
    """
    Create MongoDB client with proper TLS configuration.

    Returns:
        MongoClient instance
    """
    load_dotenv()
    mongo_url = os.getenv("MONGO_DB_URL")

    if not mongo_url:
        raise ValueError("MONGO_DB_URL not found in .env file")

    try:
        client = MongoClient(mongo_url, tlsCAFile=certifi.where())
        client.admin.command('ping')
        return client
    except Exception as e:
        raise ConnectionError(f"Failed to connect to MongoDB: {e}")


def get_vector_store() -> MongoDBAtlasVectorSearch:
    """
    Initialize MongoDB Atlas Vector Store for semantic search.

    Returns:
        MongoDBAtlasVectorSearch instance
    """
    load_dotenv()
    openai_key = os.getenv("OPENAI_API_KEY")

    if not openai_key:
        raise ValueError("OPENAI_API_KEY not found in .env file")

    client = get_mongo_client()
    collection = client[DB_NAME][COLLECTION_NAME]

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=openai_key
    )

    vector_store = MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=INDEX_NAME
    )

    return vector_store


def load_documents_for_bm25(limit: Optional[int] = None) -> List[Document]:
    """
    Load documents from MongoDB for BM25 search.

    Extracts Jira-specific metadata:
    - issue_key: Jira ticket identifier (e.g., "PROJ-123")
    - source_type: "title" or "description"
    - summary: Ticket title/summary
    - header_path_string: Section path for description chunks
    - Optional: status, priority, issue_type, project_key

    Args:
        limit: Optional limit on number of documents to load

    Returns:
        List of Document objects with text content and metadata
    """
    client = get_mongo_client()
    collection = client[DB_NAME][COLLECTION_NAME]

    # Query all documents (or limited set)
    query = {}
    cursor = collection.find(query).limit(limit) if limit else collection.find(query)

    documents = []
    for doc in cursor:
        # Extract text content
        text = doc.get("text", "")

        if not text:
            continue

        # Build metadata mapping from Jira fields
        metadata = {
            "issue_key": doc.get("issue_key", "Unknown"),
            "source_type": doc.get("source_type", "Unknown"),
            "summary": doc.get("summary", "Unknown"),
            "_id": str(doc.get("_id", "")),  # For deduplication
        }

        # Add full_description if present
        if "full_description" in doc:
            metadata["full_description"] = doc["full_description"]

        # Add description-specific metadata
        if doc.get("source_type") == "description":
            if "header_path_string" in doc:
                metadata["header_path_string"] = doc["header_path_string"]
            if "header_level" in doc:
                metadata["header_level"] = doc["header_level"]
            if "header_path" in doc:
                metadata["header_path"] = doc["header_path"]

        # Add optional fields if present
        for field in ["status", "priority", "issue_type", "project_key"]:
            if field in doc:
                metadata[field] = doc[field]

        documents.append(Document(
            page_content=text,
            metadata=metadata
        ))

    print(f"Loaded {len(documents)} documents for BM25 search")
    return documents


def reciprocal_rank_fusion(
    result_lists: List[List[Document]],
    weights: List[float],
    k: int = 60,
    title_boost: float = 1.5,
    header_boost: float = 1.3,
    score_threshold: Optional[float] = 0.01
) -> List[Tuple[Document, float]]:
    """
    Combine multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    RRF formula: score(doc) = sum over all lists of: weight / (k + rank(doc))

    Score boosts are applied after RRF calculation:
    - Title matches (source_type='title'): multiplied by title_boost
    - Header path matches (has header_path_string): multiplied by header_boost

    Args:
        result_lists: List of ranked document lists (one per retrieval method)
        weights: Weight for each result list (should sum to 1.0)
        k: RRF constant (default: 60, standard value from literature)
        title_boost: Score multiplier for title documents (default: 1.5)
        header_boost: Score multiplier for documents with header paths (default: 1.3)
        score_threshold: Minimum score threshold to include document (default: None, no filtering)
                        Typical values: 0.01-0.05 for filtering low-relevance results

    Returns:
        List of (Document, score) tuples sorted by boosted RRF score descending
        Documents below score_threshold are excluded if threshold is set
    """
    if len(result_lists) != len(weights):
        raise ValueError(f"Number of result lists ({len(result_lists)}) must match number of weights ({len(weights)})")

    # Use document _id for deduplication (stored in metadata)
    rrf_scores = defaultdict(float)
    doc_map = {}  # Map _id -> Document

    for result_list, weight in zip(result_lists, weights):
        for rank, doc in enumerate(result_list, start=1):
            doc_id = doc.metadata.get("_id", id(doc))  # Fallback to object id

            # RRF formula
            rrf_scores[doc_id] += weight / (k + rank)

            # Store document reference
            if doc_id not in doc_map:
                doc_map[doc_id] = doc

    # Apply metadata-based score boosts
    boosted_scores = []
    filtered_count = 0

    for doc_id, base_score in rrf_scores.items():
        doc = doc_map[doc_id]
        score = base_score

        # Boost title matches
        if doc.metadata.get('source_type') == 'title':
            score *= title_boost

        # Boost documents with header paths (structured sections)
        elif doc.metadata.get('header_path_string'):
            score *= header_boost

        # Apply score threshold filtering
        if score_threshold is not None and score < score_threshold:
            filtered_count += 1
            continue

        boosted_scores.append((doc, score))

    # Log filtering information if threshold was applied
    if score_threshold is not None and filtered_count > 0:
        print(f"  Filtered {filtered_count} documents below threshold {score_threshold:.4f}")

    # Sort by boosted score descending
    sorted_results = sorted(boosted_scores, key=lambda x: x[1], reverse=True)

    return sorted_results


def compute_score_statistics(documents_with_scores: List[Tuple[Document, float]]) -> Dict:
    """
    Compute statistics about retrieval scores to help determine appropriate thresholds.

    Args:
        documents_with_scores: List of (Document, score) tuples

    Returns:
        Dict with score statistics: min, max, mean, median, std, percentiles
    """
    if not documents_with_scores:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "count": 0
        }

    scores = [score for _, score in documents_with_scores]
    scores_sorted = sorted(scores)

    stats = {
        "min": min(scores),
        "max": max(scores),
        "mean": sum(scores) / len(scores),
        "median": scores_sorted[len(scores) // 2],
        "count": len(scores),
        "p10": scores_sorted[max(0, int(len(scores) * 0.1))],
        "p25": scores_sorted[max(0, int(len(scores) * 0.25))],
        "p75": scores_sorted[max(0, int(len(scores) * 0.75))],
        "p90": scores_sorted[max(0, int(len(scores) * 0.9))],
    }

    return stats


def hybrid_search(
    query: str,
    k: int = 5,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
    rrf_k: int = 60,
    title_boost: float = 1.5,
    header_boost: float = 1.3,
    score_threshold: Optional[float] = None,
    vector_store: Optional[MongoDBAtlasVectorSearch] = None,
    bm25_docs: Optional[List[Document]] = None
) -> List[Document]:
    """
    Perform hybrid search combining BM25 and vector search with RRF.

    Args:
        query: Search query string
        k: Number of results to return
        bm25_weight: Weight for BM25 results (default: 0.5)
        vector_weight: Weight for vector results (default: 0.5)
        rrf_k: RRF constant (default: 60)
        title_boost: Score multiplier for title documents (default: 1.5)
        header_boost: Score multiplier for documents with header paths (default: 1.3)
        score_threshold: Minimum score to include document (default: None, no filtering)
        vector_store: Pre-initialized vector store (optional)
        bm25_docs: Pre-loaded documents for BM25 (optional)

    Returns:
        List of top k documents ranked by hybrid RRF score
        May return fewer than k documents if score_threshold filters results
    """
    # Initialize retrievers if not provided
    if vector_store is None:
        vector_store = get_vector_store()

    if bm25_docs is None:
        bm25_docs = load_documents_for_bm25()

    # Perform BM25 search
    bm25_retriever = BM25Retriever.from_documents(bm25_docs)
    bm25_retriever.k = k * 2  # Retrieve more for fusion
    bm25_results = bm25_retriever.invoke(query)

    # Perform vector search
    vector_results = vector_store.similarity_search(query, k=k * 2)

    # Combine using RRF with metadata boosts and score filtering
    fused_results = reciprocal_rank_fusion(
        result_lists=[bm25_results, vector_results],
        weights=[bm25_weight, vector_weight],
        k=rrf_k,
        title_boost=title_boost,
        header_boost=header_boost,
        score_threshold=score_threshold
    )

    # Return top k documents (without scores)
    # Note: May return fewer than k if score_threshold filtered results
    return [doc for doc, score in fused_results[:k]]


def retrieve_and_compare(
    query: str,
    k: int = 5,
    show_overlap: bool = True
) -> Dict[str, List[Document]]:
    """
    Compare BM25, Vector, and Hybrid search results side-by-side.

    Args:
        query: Search query string
        k: Number of results to return per method
        show_overlap: Whether to show overlap analysis

    Returns:
        Dict with keys 'bm25', 'vector', 'hybrid' containing result lists
    """
    print(f"\n{'='*80}")
    print(f"QUERY: {query}")
    print(f"{'='*80}\n")

    # Initialize shared resources
    vector_store = get_vector_store()
    bm25_docs = load_documents_for_bm25()

    # BM25 Search
    print("Running BM25 (keyword) search...")
    bm25_retriever = BM25Retriever.from_documents(bm25_docs)
    bm25_retriever.k = k
    bm25_results = bm25_retriever.invoke(query)

    # Vector Search
    print("Running vector (semantic) search...")
    vector_results = vector_store.similarity_search(query, k=k)

    # Hybrid Search
    print("Running hybrid (BM25 + Vector) search...")
    hybrid_results = hybrid_search(
        query=query,
        k=k,
        vector_store=vector_store,
        bm25_docs=bm25_docs
    )

    # Show overlap analysis
    if show_overlap:
        print("\n" + "─"*80)
        print("OVERLAP ANALYSIS")
        print("─"*80)

        bm25_ids = set(doc.metadata.get("_id") for doc in bm25_results)
        vector_ids = set(doc.metadata.get("_id") for doc in vector_results)
        hybrid_ids = set(doc.metadata.get("_id") for doc in hybrid_results)

        all_ids = bm25_ids | vector_ids | hybrid_ids

        print(f"\nUnique documents across all methods: {len(all_ids)}")
        print(f"  BM25 only: {len(bm25_ids - vector_ids - hybrid_ids)}")
        print(f"  Vector only: {len(vector_ids - bm25_ids - hybrid_ids)}")
        print(f"  Hybrid only: {len(hybrid_ids - bm25_ids - vector_ids)}")
        print(f"  BM25 ∩ Vector: {len(bm25_ids & vector_ids)}")
        print(f"  BM25 ∩ Hybrid: {len(bm25_ids & hybrid_ids)}")
        print(f"  Vector ∩ Hybrid: {len(vector_ids & hybrid_ids)}")
        print(f"  All three: {len(bm25_ids & vector_ids & hybrid_ids)}")

    return {
        "bm25": bm25_results,
        "vector": vector_results,
        "hybrid": hybrid_results
    }


def format_retrieved_context(documents: List[Document]) -> str:
    """
    Format retrieved documents with Jira-specific metadata.

    Display format:
    - Issue key
    - Source type (title or description)
    - Summary
    - Section path (for description chunks)
    - Content preview

    Args:
        documents: List of Document objects to format

    Returns:
        Formatted string ready for display
    """
    if not documents:
        return "No documents retrieved."

    output = []

    for i, doc in enumerate(documents, 1):
        output.append(f"[Document {i}]")
        output.append(f"Issue: {doc.metadata.get('issue_key', 'Unknown')}")
        output.append(f"Type: {doc.metadata.get('source_type', 'Unknown')}")
        output.append(f"Summary: {doc.metadata.get('summary', 'Unknown')}")

        # Add section path for description chunks
        if doc.metadata.get('source_type') == 'description':
            header_path = doc.metadata.get('header_path_string', 'N/A')
            output.append(f"Section: {header_path}")

        # Add content preview
        content = doc.page_content
        if len(content) > 300:
            output.append(f"Content ({len(content)} chars):")
            output.append(f"{content[:300]}...")
        else:
            output.append(f"Content ({len(content)} chars):")
            output.append(f"{content}")

        output.append("")  # Blank line between documents

    return "\n".join(output)


def debug_collection():
    """
    Debug function to check collection status and show sample documents.
    """
    print("\n" + "="*80)
    print("MONGODB COLLECTION DEBUG INFO")
    print("="*80 + "\n")

    try:
        client = get_mongo_client()
        collection = client[DB_NAME][COLLECTION_NAME]

        # Document count
        doc_count = collection.count_documents({})
        print(f"Collection: {DB_NAME}.{COLLECTION_NAME}")
        print(f"Total documents: {doc_count}")

        if doc_count == 0:
            print("\n⚠️  Collection is empty! Run ingestion.py first.")
            return

        # Count by source type
        title_count = collection.count_documents({"source_type": "title"})
        desc_count = collection.count_documents({"source_type": "description"})
        print(f"  - Title documents: {title_count}")
        print(f"  - Description documents: {desc_count}")

        # Sample document
        print("\nSample document:")
        sample = collection.find_one()
        if sample:
            print(f"  Issue: {sample.get('issue_key', 'N/A')}")
            print(f"  Source: {sample.get('source_type', 'N/A')}")
            print(f"  Summary: {sample.get('summary', 'N/A')[:60]}...")
            print(f"  Text length: {len(sample.get('text', ''))} chars")
            print(f"  Has embedding: {('embedding' in sample)}")

            # Show metadata fields
            metadata_fields = [k for k in sample.keys() if k not in ['_id', 'text', 'embedding']]
            print(f"  Metadata fields: {', '.join(metadata_fields)}")

        # List unique issue keys
        unique_issues = collection.distinct("issue_key")
        print(f"\nUnique issues: {len(unique_issues)}")
        if len(unique_issues) <= 10:
            print(f"  Issues: {', '.join(unique_issues)}")
        else:
            print(f"  Sample issues: {', '.join(unique_issues[:10])}...")

        print("\n✓ Collection is ready for retrieval")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


def main():
    """
    Main function: Test hybrid retrieval with Jira-specific queries.
    """
    print("\n" + "="*80)
    print("HYBRID SEARCH RETRIEVAL TEST")
    print("="*80)

    # Debug collection first
    debug_collection()

    # Test queries showcasing different strengths
    test_queries = [
        # BM25 strength: exact term matching
        ("OAuth authentication", "BM25 strength (exact terms)"),

        # Vector strength: semantic understanding
        ("How do we handle user login?", "Vector strength (semantic)"),

        # Hybrid strength: combination of both
        ("authentication middleware setup", "Hybrid strength (terms + concept)"),
    ]

    for query, description in test_queries:
        print(f"\n{'='*80}")
        print(f"TEST: {description}")
        print(f"{'='*80}")

        # Compare all three methods
        results = retrieve_and_compare(query, k=5)

        # Display BM25 results
        print("\n" + "─"*80)
        print("BM25 RESULTS")
        print("─"*80)
        print(format_retrieved_context(results["bm25"]))

        # Display Vector results
        print("\n" + "─"*80)
        print("VECTOR RESULTS")
        print("─"*80)
        print(format_retrieved_context(results["vector"]))

        # Display Hybrid results
        print("\n" + "─"*80)
        print("HYBRID RESULTS")
        print("─"*80)
        print(format_retrieved_context(results["hybrid"]))

    print("\n" + "="*80)
    print("TEST COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
