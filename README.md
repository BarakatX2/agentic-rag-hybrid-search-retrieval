# Product History: Agentic RAG for Jira Tickets

A sophisticated RAG (Retrieval-Augmented Generation) pipeline for querying Jira ticket history with intelligent query analysis and hybrid search capabilities.

## Overview

This system ingests Jira CSV exports into a vector database and enables natural language Q&A over product development history. The pipeline features **agentic query analysis** that automatically selects the optimal retrieval strategy for each question.

## Architecture

### 1. **Ingestion** (`ingestion.py`)

Transforms Jira tickets into searchable embeddings:

- **Intelligent Chunking**: Parses markdown structure using graph-based analysis to preserve hierarchical context
- **Dual Indexing**: Creates separate embeddings for ticket titles and description sections
- **Rich Metadata**: Preserves issue keys, status, priority, and header paths for precise retrieval
- **Storage**: MongoDB Atlas with OpenAI `text-embedding-3-small` embeddings (1536 dimensions)

**Key Feature**: Description chunking respects markdown headers, maintaining section context through header path metadata (e.g., "Setup → Configuration → Environment Variables").

### 2. **Retrieval** (`retrieval.py`)

Hybrid search combining complementary approaches:

- **BM25 (Keyword Search)**: Excellent for exact terms, issue keys, and technical jargon
- **Vector Search (Semantic)**: Captures conceptual similarity and paraphrased queries
- **Reciprocal Rank Fusion (RRF)**: Intelligently merges both methods with configurable weights
- **Smart Boosting**: Amplifies title matches (1.5x) and structured sections (1.3x) in final ranking

**Result**: Balanced retrieval that handles both "find PROJ-123" and "how do we authenticate users?" equally well.

### 3. **Generation** (`generation.py`)

Agentic answer generation with query-adaptive retrieval:

**Agentic Intelligence**:
1. **Preliminary Retrieval**: Executes initial hybrid search to assess result quality
2. **Query Analysis**: LLM analyzes the query and preliminary results to determine:
   - Optimal retrieval strategy (hybrid, vector_heavy, bm25_heavy, vector_only, bm25_only)
   - Number of documents to retrieve (3-10)
   - Issue type filters (Story, Bug, Task, Epic)
3. **Strategic Execution**: Runs final retrieval with selected strategy
4. **Contextual Generation**: LLM generates grounded answer from retrieved context

**Example**: A conceptual query like "How do we handle sessions?" triggers `vector_heavy` strategy (70% semantic), while "OAuth configuration" triggers `bm25_heavy` (70% keyword).

**Models**: Uses `gpt-4o-mini` for both query analysis and generation (fast, cost-effective).

### 4. **Evaluation** (`evals/groundedness.py`)

LLM-as-judge evaluation for answer quality:

- **Groundedness Assessment**: Verifies answers are faithful to retrieved documents (no hallucinations)
- **Detailed Reporting**: Per-query breakdown with reasoning for failures

## Quick Start

### 1. Setup Environment

```bash
# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Add your MONGO_DB_URL and OPENAI_API_KEY
```

### 2. Ingest Jira Data

```bash
# Preview documents (dry run)
./ingestion.py path/to/jira_export.csv --dry-run

# Ingest to MongoDB
./ingestion.py path/to/jira_export.csv

# Clear and re-ingest
./ingestion.py path/to/jira_export.csv --clear
```

### 3. Query Your Data

```bash
# Interactive mode with smart query analysis
./generation.py

# Single query
./generation.py "What authentication work was completed?"

# Compare retrieval strategies
./retrieval.py
```

### 4. Evaluate Performance

```bash
# Run groundedness evaluation
./evals/groundedness.py

# Evaluate single question
./evals/groundedness.py --question "How does session management work?"

# Save results to file
./evals/groundedness.py --output results.json
```

## Key Features

**🤖 Agentic Behavior**: System autonomously selects retrieval strategy based on query characteristics and preliminary results—no manual tuning required.

**🎯 Hybrid Search**: Combines lexical (BM25) and semantic (vector) search for comprehensive coverage.

**📊 Structured Context**: Graph-based markdown parsing preserves hierarchical relationships in ticket descriptions.

**🔍 Smart Filtering**: Automatic issue type filtering based on query intent (e.g., "What bugs..." filters to Bug issues).

**📈 Built-in Evaluation**: LLM-as-judge assessment for groundedness and hallucination detection.

**🔗 LangSmith Integration**: Set `LANGCHAIN_TRACING_V2=true` for full observability and debugging.

## Technical Highlights

- **Chunking Strategy**: Graph-based markdown parser with configurable chunk size (1000 chars) and overlap (200 chars)
- **Embedding Model**: OpenAI `text-embedding-3-small` (~$0.00002 per 1K tokens)
- **Retrieval Weights**: Default 50/50 BM25-Vector split; adapts from 30/70 to 70/30 based on query analysis
- **RRF Parameter**: k=60 (standard value from literature)
- **Generation Temperature**: 0 (deterministic for consistency)

## Dependencies

Core libraries: LangChain, OpenAI, MongoDB, NetworkX, pandas. See `requirements.txt` for versions.

## Files

- `ingestion.py` - Jira CSV to MongoDB ingestion with intelligent chunking
- `retrieval.py` - Hybrid search with RRF fusion and smart boosting
- `generation.py` - Agentic query analysis and answer generation
- `evals/groundedness.py` - LLM-as-judge groundedness evaluation
- `test_ingestion.py` - Unit tests for ingestion logic

---

**Built for product managers and engineers who need intelligent access to historical Jira data through natural language.**
