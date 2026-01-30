#!/usr/bin/env python3
"""
LLM Generation with Query Analysis

Uses an LLM to analyze the user's query and determine the optimal
retrieval strategy before executing the search and generating an answer.

Retrieval Strategies:
1. hybrid - Balanced BM25 + vector search (default)
2. vector_heavy - Semantic search (conceptual questions)
3. bm25_heavy - Keyword search (specific terms, issue keys)
4. vector_only - Pure semantic search
5. bm25_only - Pure keyword search

LangSmith Integration:
- Set LANGCHAIN_TRACING_V2=true in .env to enable tracing
- Set LANGCHAIN_API_KEY=your_key in .env
- Set LANGCHAIN_PROJECT=your_project_name (optional)
"""

import os
import sys
from typing import Dict, List, Tuple, Optional

from dotenv import load_dotenv

# Load environment variables (includes LangSmith config)
load_dotenv()
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

# Import from existing modules
from retrieval import (
    hybrid_search,
    get_vector_store,
    load_documents_for_bm25,
    reciprocal_rank_fusion
)
from langchain_community.retrievers import BM25Retriever


# Shared RAG system prompt for answer generation
RAG_SYSTEM_PROMPT = """You are a product manager that answers questions about Jira tickets, product development, history of development, and knowledge of product features.

Use ONLY the information from the context below to answer the question.
Each document shows:
- Full ticket description (complete context)
- Relevant section that matched the query

If the context doesn't contain enough information, acknowledge what you can answer and what's missing.
Avoid including implied or inferred information if that information is not directly referenced within the context.
Cite specific issue keys (e.g., PROJ-1454) when referencing information.
Be concise but thorough in your answers."""


def format_context_for_llm(documents: List[Document]) -> str:
    """
    Format retrieved documents for LLM with full ticket context.

    Each document includes:
    - Basic metadata (issue key, type, status, priority, etc.)
    - Full ticket description (complete context)
    - Relevant section that matched the query

    Args:
        documents: List of Document objects from retrieval

    Returns:
        Formatted string with complete ticket information
    """
    if not documents:
        return "No relevant documents found."

    parts = []

    for i, doc in enumerate(documents, 1):
        # Extract metadata
        issue_key = doc.metadata.get('issue_key', 'Unknown')
        source_type = doc.metadata.get('source_type', 'Unknown')
        summary = doc.metadata.get('summary', 'Unknown')
        status = doc.metadata.get('status', 'Unknown')
        priority = doc.metadata.get('priority', 'Unknown')
        issue_type = doc.metadata.get('issue_type', 'Unknown')
        full_description = doc.metadata.get('full_description', 'N/A')

        # Build document entry
        doc_text = [
            f"[Document {i}]",
            f"Issue: {issue_key}",
            f"Type: {source_type}",
            f"Status: {status}",
            f"Priority: {priority}",
            f"Issue Type: {issue_type}",
            f"Summary: {summary}",
            "",
            "Full Ticket Description:",
            full_description,
            "",
        ]

        # Add section info for description chunks
        if source_type == 'description':
            header_path = doc.metadata.get('header_path_string', 'N/A')
            doc_text.append(f"Relevant Section: {header_path}")

        doc_text.extend([
            "Relevant Content:",
            doc.page_content,
        ])

        parts.append("\n".join(doc_text))

    return "\n\n---\n\n".join(parts)


def generate_answer_from_context(question: str, context: str, model: str = "gpt-4o-mini", temperature: float = 0) -> str:
    """
    Generate an answer from a question and pre-formatted context.

    This is a simplified version for use in evaluations or when you already
    have formatted context. For full RAG pipeline with query analysis,
    use smart_generate_answer instead.

    Args:
        question: User's question
        context: Pre-formatted context string
        model: OpenAI model to use
        temperature: LLM temperature (0 = deterministic)

    Returns:
        Generated answer string
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        raise ValueError("OPENAI_API_KEY not found in .env file")

    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("user", "Context:\n\n{context}\n\nQuestion: {question}")
    ])

    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        openai_api_key=openai_key
    )

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    return response.content


class PreliminaryResults(BaseModel):
    """Results from preliminary retrieval pass."""

    num_results: int = Field(description="Number of documents retrieved")
    quality_summary: str = Field(description="Summary of result quality (high/medium/low)")
    top_scores: List[float] = Field(description="Top 3 similarity scores if available")
    has_exact_matches: bool = Field(description="Whether exact keyword matches were found")


class QueryAnalysis(BaseModel):
    """Analysis of user query to determine optimal retrieval strategy."""

    strategy: str = Field(
        description="Retrieval strategy: 'hybrid', 'vector_heavy', 'bm25_heavy', 'vector_only', or 'bm25_only'"
    )
    reasoning: str = Field(
        description="Brief explanation of why this strategy was chosen"
    )
    k: int = Field(
        description="Number of documents to retrieve (3-10)",
        ge=3,
        le=10
    )
    issue_type_filter: Optional[str] = Field(
        default=None,
        description="Issue type to filter on: 'Story', 'Bug', 'Task', 'Epic', 'Sub-task', or null for no filter"
    )


def preliminary_retrieval(
    query: str,
    vector_store=None,
    bm25_docs=None,
    k: int = 10
) -> Tuple[List[Document], PreliminaryResults]:
    """
    Perform preliminary retrieval to assess result quality.

    This initial search helps the LLM understand what kind of results
    are available before determining the optimal retrieval strategy.

    Args:
        query: User's question
        vector_store: Pre-initialized vector store (optional)
        bm25_docs: Pre-loaded BM25 documents (optional)
        k: Number of documents to retrieve for assessment

    Returns:
        Tuple of (documents, preliminary_results)
    """
    # Initialize if needed
    if vector_store is None:
        vector_store = get_vector_store()
    if bm25_docs is None:
        bm25_docs = load_documents_for_bm25()

    # Use hybrid search as default preliminary strategy
    bm25_retriever = BM25Retriever.from_documents(bm25_docs)
    bm25_retriever.k = k * 2
    bm25_results = bm25_retriever.invoke(query)

    # Get vector results with scores
    vector_results_with_scores = vector_store.similarity_search_with_score(query, k=k * 2)
    vector_results = [doc for doc, score in vector_results_with_scores]

    # Get top scores (lower is better for some distance metrics, but we'll use them as-is)
    top_scores = [score for _, score in vector_results_with_scores[:3]]

    # Fuse results with metadata boosts
    fused_results = reciprocal_rank_fusion(
        result_lists=[bm25_results, vector_results],
        weights=[0.5, 0.5],
        k=60,
        title_boost=1.5,
        header_boost=1.3
    )
    documents = [doc for doc, score in fused_results[:k]]

    # Assess quality
    num_results = len(documents)

    # Check for exact keyword matches in BM25 results
    has_exact_matches = len(bm25_results) > 0 and any(
        query.lower() in doc.page_content.lower() for doc in bm25_results[:3]
    )

    # Assess quality based on scores and number of results
    if num_results >= 8 and (len(top_scores) > 0 and top_scores[0] < 0.3):
        quality_summary = "high"
    elif num_results >= 5:
        quality_summary = "medium"
    else:
        quality_summary = "low"

    preliminary_results = PreliminaryResults(
        num_results=num_results,
        quality_summary=quality_summary,
        top_scores=top_scores,
        has_exact_matches=has_exact_matches
    )

    return documents, preliminary_results


def analyze_query(query: str, preliminary_results: PreliminaryResults = None) -> QueryAnalysis:
    """
    Analyze user query to determine optimal retrieval strategy.

    Uses an LLM to understand the query intent and select:
    - Retrieval strategy (hybrid, vector_heavy, etc.)
    - Number of documents to retrieve
    - Optional filters

    Args:
        query: User's question
        preliminary_results: Results from initial retrieval pass (optional)

    Returns:
        QueryAnalysis with strategy recommendations

    Note:
        LangSmith tracing enabled if LANGCHAIN_TRACING_V2=true in .env
    """
    openai_key = os.getenv("OPENAI_API_KEY")

    if not openai_key:
        raise ValueError("OPENAI_API_KEY not found in .env file")

    # Setup parser
    parser = PydanticOutputParser(pydantic_object=QueryAnalysis)

    # Build preliminary results context
    prelim_context = ""
    if preliminary_results:
        prelim_context = f"""

**Preliminary Retrieval Results:**
- Number of results found: {preliminary_results.num_results}
- Result quality: {preliminary_results.quality_summary}
- Has exact keyword matches: {preliminary_results.has_exact_matches}
- Top similarity scores: {preliminary_results.top_scores[:3] if preliminary_results.top_scores else 'N/A'}

Use this information to inform your strategy:
- If quality is low and no exact matches: try different strategy or adjust k
- If exact matches found: BM25 strategies may work well
- If quality is high with good scores: current approach is working
- If few results: increase k to retrieve more documents
"""

    # Create prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a query analysis expert for a Jira ticket search system.

Analyze the user's query and determine the optimal retrieval strategy:{prelim_context}

**Your Goal:** Based on the query AND the preliminary results (if provided), select the best strategy for the final retrieval AND determine if an issue type filter should be applied.

**Strategies:**
1. **hybrid** (default): Balanced BM25 + vector search
   - Use for: General questions, mixed semantic + keyword needs
   - Example: "What authentication work was done?"

2. **vector_heavy** (70% vector, 30% BM25): Emphasize semantic search
   - Use for: Conceptual questions, "how do we", "what approach"
   - Example: "How do we handle user sessions?"

3. **bm25_heavy** (70% BM25, 30% vector): Emphasize keyword search
   - Use for: Specific terms, acronyms, technical jargon
   - Example: "OAuth configuration", "Redis implementation"

4. **vector_only**: Pure semantic search
   - Use for: Abstract questions, no specific terms
   - Example: "What security improvements were made?"

5. **bm25_only**: Pure keyword search
   - Use for: Exact matches, issue keys
   - Example: "PROJ-1454", "find tickets mentioning JWT"

**Issue Type Filtering:**
Analyze if the user is asking specifically about a certain Jira issue type:
- **Story**: User stories, features, new functionality
  - Keywords: "stories", "features", "user story"
- **Bug**: Defects, issues, problems fixed
  - Keywords: "bugs", "defects", "issues", "fixes", "problems"
- **Task**: Technical tasks, chores
  - Keywords: "tasks", "chores"
- **Epic**: Large initiatives, projects
  - Keywords: "epics", "initiatives", "projects"
- **Sub-task**: Sub-tasks of parent issues
  - Keywords: "sub-tasks", "subtasks"
- **null**: No specific issue type mentioned (default)
  - Use when query doesn't specifically mention an issue type

**Guidelines:**
- If query is conceptual/abstract: use vector_heavy or vector_only
- If query is only specific technical or proprietary terms: use bm25_heavy
- If query is a mix: use hybrid
- For k (number of docs): Use 10-25 for specific queries, adjust based on preliminary results
- For issue_type_filter: Only set if user explicitly asks about a specific issue type

{format_instructions}"""),
        ("user", "Query: {query}")
    ])

    # Create LLM
    llm = ChatOpenAI(
        model="gpt-4o-mini",  # Fast and cheap for query analysis
        temperature=0,
        openai_api_key=openai_key
    )

    # Create chain
    chain = prompt | llm | parser

    # Analyze query
    try:
        analysis = chain.invoke({
            "query": query,
            "prelim_context": prelim_context,
            "format_instructions": parser.get_format_instructions()
        })
        return analysis
    except Exception as e:
        # Fallback to default strategy
        print(f"⚠️  Query analysis failed, using default strategy: {e}")
        return QueryAnalysis(
            strategy="hybrid",
            reasoning="Default strategy due to analysis error",
            k=5,
            issue_type_filter=None
        )


def execute_retrieval(
    query: str,
    analysis: QueryAnalysis,
    vector_store=None,
    bm25_docs=None
) -> List[Document]:
    """
    Execute retrieval based on query analysis.

    Args:
        query: User's question
        analysis: Query analysis with strategy
        vector_store: Pre-initialized vector store (optional)
        bm25_docs: Pre-loaded BM25 documents (optional)

    Returns:
        List of retrieved documents
    """
    # Initialize if needed
    if vector_store is None:
        vector_store = get_vector_store()
    if bm25_docs is None:
        bm25_docs = load_documents_for_bm25()

    strategy = analysis.strategy
    k = analysis.k

    # Apply issue type filter if specified
    if analysis.issue_type_filter:
        print(f"🔍 Filtering for issue type: {analysis.issue_type_filter}")
        bm25_docs = [doc for doc in bm25_docs if doc.metadata.get('issue_type') == analysis.issue_type_filter]
        print(f"   Filtered to {len(bm25_docs)} documents")

        if len(bm25_docs) == 0:
            print(f"⚠️  No documents found with issue_type='{analysis.issue_type_filter}'")
            return []

    # Build MongoDB pre-filter for vector search if needed
    pre_filter = {}
    if analysis.issue_type_filter:
        pre_filter = {"issue_type": analysis.issue_type_filter}

    # Execute based on strategy
    if strategy == "hybrid":
        # Balanced hybrid search (50/50)
        bm25_retriever = BM25Retriever.from_documents(bm25_docs)
        bm25_retriever.k = k * 2
        bm25_results = bm25_retriever.invoke(query)

        if pre_filter:
            vector_results = vector_store.similarity_search(query, k=k * 2, pre_filter=pre_filter)
        else:
            vector_results = vector_store.similarity_search(query, k=k * 2)

        fused_results = reciprocal_rank_fusion(
            result_lists=[bm25_results, vector_results],
            weights=[0.5, 0.5],
            k=60,
            title_boost=1.5,
            header_boost=1.3
        )
        return [doc for doc, score in fused_results[:k]]

    elif strategy == "vector_heavy":
        # Vector-heavy hybrid (70% vector, 30% BM25)
        bm25_retriever = BM25Retriever.from_documents(bm25_docs)
        bm25_retriever.k = k * 2
        bm25_results = bm25_retriever.invoke(query)

        if pre_filter:
            vector_results = vector_store.similarity_search(query, k=k * 2, pre_filter=pre_filter)
        else:
            vector_results = vector_store.similarity_search(query, k=k * 2)

        fused_results = reciprocal_rank_fusion(
            result_lists=[bm25_results, vector_results],
            weights=[0.3, 0.7],
            k=60,
            title_boost=1.5,
            header_boost=1.3
        )
        return [doc for doc, score in fused_results[:k]]

    elif strategy == "bm25_heavy":
        # BM25-heavy hybrid (70% BM25, 30% vector)
        bm25_retriever = BM25Retriever.from_documents(bm25_docs)
        bm25_retriever.k = k * 2
        bm25_results = bm25_retriever.invoke(query)

        if pre_filter:
            vector_results = vector_store.similarity_search(query, k=k * 2, pre_filter=pre_filter)
        else:
            vector_results = vector_store.similarity_search(query, k=k * 2)

        fused_results = reciprocal_rank_fusion(
            result_lists=[bm25_results, vector_results],
            weights=[0.7, 0.3],
            k=60,
            title_boost=1.5,
            header_boost=1.3
        )
        return [doc for doc, score in fused_results[:k]]

    elif strategy == "vector_only":
        # Pure vector search
        if pre_filter:
            return vector_store.similarity_search(query, k=k, pre_filter=pre_filter)
        else:
            return vector_store.similarity_search(query, k=k)

    elif strategy == "bm25_only":
        # Pure BM25 search
        bm25_retriever = BM25Retriever.from_documents(bm25_docs)
        bm25_retriever.k = k
        return bm25_retriever.invoke(query)

    else:
        # Fallback to hybrid
        print(f"⚠️  Unknown strategy '{strategy}', using hybrid")
        return hybrid_search(query, k=k, vector_store=vector_store, bm25_docs=bm25_docs)


def smart_generate_answer(
    query: str,
    show_analysis: bool = True,
    vector_store=None,
    bm25_docs=None
) -> Dict:
    """
    Generate answer with smart query analysis.

    Steps:
    1. Perform preliminary retrieval to assess result quality
    2. Analyze query with preliminary results to determine optimal strategy
    3. Execute final retrieval with selected strategy
    4. Format context and generate answer

    Args:
        query: User's question
        show_analysis: Whether to display query analysis

    Returns:
        Dict with answer, sources, analysis, etc.

    Note:
        LangSmith tracing enabled if LANGCHAIN_TRACING_V2=true in .env
        View traces at: https://smith.langchain.com
    """
    openai_key = os.getenv("OPENAI_API_KEY")

    if not openai_key:
        raise ValueError("OPENAI_API_KEY not found in .env file")

    # Initialize resources if not provided
    if vector_store is None or bm25_docs is None:
        print("📚 Loading resources...")
        if vector_store is None:
            vector_store = get_vector_store()
        if bm25_docs is None:
            bm25_docs = load_documents_for_bm25()

    # Step 1: Preliminary retrieval
    if show_analysis:
        print("🔍 Performing preliminary retrieval...")

    prelim_docs, prelim_results = preliminary_retrieval(
        query,
        vector_store=vector_store,
        bm25_docs=bm25_docs
    )

    if show_analysis:
        print(f"Preliminary results: {prelim_results.num_results} documents")
        print(f"Quality: {prelim_results.quality_summary}")
        print(f"Exact matches: {prelim_results.has_exact_matches}\n")

    # Step 2: Analyze query with preliminary results
    if show_analysis:
        print("🔍 Analyzing query with preliminary results...")

    analysis = analyze_query(query, preliminary_results=prelim_results)

    if show_analysis:
        print(f"Strategy: {analysis.strategy}")
        print(f"Reasoning: {analysis.reasoning}")
        print(f"Documents to retrieve: {analysis.k}")
        if analysis.issue_type_filter:
            print(f"Issue Type Filter: {analysis.issue_type_filter}")
        print()

    # Step 3: Execute final retrieval
    print("📚 Executing final retrieval...")
    documents = execute_retrieval(
        query,
        analysis,
        vector_store=vector_store,
        bm25_docs=bm25_docs
    )

    if not documents:
        return {
            "answer": "No relevant documents found for your query.",
            "sources": [],
            "num_documents": 0,
            "context": "",
            "analysis": analysis,
            "preliminary_results": prelim_results.model_dump()
        }

    # Step 3: Format context
    print("📝 Formatting context...")
    context = format_context_for_llm(documents)

    # Step 4: Generate answer
    print("🤖 Generating answer...\n")

    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("user", "Context:\n\n{context}\n\nQuestion: {question}")
    ])

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        openai_api_key=openai_key
    )

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": query})

    # Extract sources
    sources = list(dict.fromkeys([doc.metadata.get('issue_key') for doc in documents]))

    return {
        "answer": response.content,
        "sources": sources,
        "num_documents": len(documents),
        "context": context,
        "analysis": analysis.model_dump(),
        "preliminary_results": prelim_results.model_dump()
    }


def interactive_mode():
    """
    Interactive mode with smart query analysis.
    """
    print("\n" + "="*80)
    print("SMART JIRA TICKET Q&A - INTERACTIVE MODE")
    print("="*80)
    print("\nThis mode analyzes your query and selects the optimal retrieval strategy.")
    print("Type your question, 'quit' to exit, or 'debug' to toggle context display.")

    # Show LangSmith status
    if os.getenv("LANGCHAIN_TRACING_V2") == "true":
        project = os.getenv("LANGCHAIN_PROJECT", "default")
        print(f"\n✓ LangSmith tracing enabled (project: {project})")
        print("  View traces at: https://smith.langchain.com")
    else:
        print("\nℹ️  LangSmith tracing disabled (set LANGCHAIN_TRACING_V2=true to enable)")
    print()

    # Pre-load resources
    print("Loading resources...")
    vector_store = get_vector_store()
    bm25_docs = load_documents_for_bm25()
    print("Ready!\n")

    show_debug = False

    while True:
        try:
            query = input("\nQuestion: ").strip()

            if not query:
                continue

            if query.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break

            if query.lower() == 'debug':
                show_debug = not show_debug
                print(f"\nDebug mode: {'ON' if show_debug else 'OFF'}")
                continue

            # Generate answer with smart analysis
            result = smart_generate_answer(
                query,
                show_analysis=True,
                vector_store=vector_store,
                bm25_docs=bm25_docs
            )

            # Display results
            print("─"*80)
            print("ANSWER")
            print("─"*80)
            print(result['answer'])

            print("\n" + "─"*80)
            print("SOURCES")
            print("─"*80)
            print(f"Retrieved {result['num_documents']} documents from: {', '.join(result['sources'])}")

            if show_debug:
                print("\n" + "─"*80)
                print("PRELIMINARY RESULTS")
                print("─"*80)
                prelim = result['preliminary_results']
                print(f"Initial documents found: {prelim['num_results']}")
                print(f"Quality assessment: {prelim['quality_summary']}")
                print(f"Has exact matches: {prelim['has_exact_matches']}")
                print(f"Top scores: {prelim['top_scores']}")

                print("\n" + "─"*80)
                print("QUERY ANALYSIS")
                print("─"*80)
                print(f"Strategy: {result['analysis']['strategy']}")
                print(f"Reasoning: {result['analysis']['reasoning']}")
                print(f"K: {result['analysis']['k']}")
                issue_filter = result['analysis'].get('issue_type_filter')
                print(f"Issue Type Filter: {issue_filter if issue_filter else 'None'}")

                print("\n" + "─"*80)
                print("DEBUG: CONTEXT SENT TO LLM")
                print("─"*80)
                print(result['context'])

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()


def main():
    """
    Main function: Run interactive mode or single query.
    """
    if len(sys.argv) > 1:
        # Single query mode
        query = " ".join(sys.argv[1:])
        print(f"\nQuery: {query}")

        result = smart_generate_answer(query, show_analysis=True)

        print("\n" + "="*80)
        print("ANSWER")
        print("="*80)
        print(result['answer'])

        print("\n" + "="*80)
        print("SOURCES")
        print("="*80)
        print(f"Retrieved {result['num_documents']} documents from: {', '.join(result['sources'])}")

        print("\n" + "="*80)
        print("PRELIMINARY RESULTS")
        print("="*80)
        prelim = result['preliminary_results']
        print(f"Initial documents found: {prelim['num_results']}")
        print(f"Quality assessment: {prelim['quality_summary']}")
        print(f"Has exact matches: {prelim['has_exact_matches']}")

        print("\n" + "="*80)
        print("QUERY ANALYSIS")
        print("="*80)
        print(f"Strategy: {result['analysis']['strategy']}")
        print(f"Reasoning: {result['analysis']['reasoning']}")
        print(f"Documents retrieved: {result['analysis']['k']}")
        issue_filter = result['analysis'].get('issue_type_filter')
        print(f"Issue Type Filter: {issue_filter if issue_filter else 'None'}")

    else:
        # Interactive mode
        interactive_mode()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
