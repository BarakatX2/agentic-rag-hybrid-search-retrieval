#!/usr/bin/env python3
"""
Jira CSV to MongoDB Atlas Vector Store Ingestion Script

Processes Jira CSV exports into MongoDB with embeddings:
- Titles: one document per ticket Summary
- Descriptions: intelligently split by markdown headers and chunked with overlap
"""

import sys
import re
import time
import argparse
from typing import List, Dict, Optional, Tuple
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
import os
import certifi
from pymongo import MongoClient
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
import networkx as nx

# Configuration Constants
DB_NAME = "product_history"
COLLECTION_NAME = "jira_ticket_embeddings"
INDEX_NAME = "vector_index"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_environment() -> Tuple[str, str]:
    """Load and validate environment variables."""
    load_dotenv()

    mongo_url = os.getenv("MONGO_DB_URL")
    openai_key = os.getenv("OPENAI_API_KEY")

    if not mongo_url:
        raise ValueError("MONGO_DB_URL not found in .env file")
    if not openai_key:
        raise ValueError("OPENAI_API_KEY not found in .env file")

    return mongo_url, openai_key


def load_jira_csv(csv_path: str) -> pd.DataFrame:
    """Load and validate Jira CSV export."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Try multiple encodings
    encodings = ['utf-8', 'latin-1', 'cp1252']
    df = None

    for encoding in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            print(f"Successfully loaded CSV with {encoding} encoding")
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue

    if df is None:
        raise ValueError(f"Could not load CSV with any supported encoding: {encodings}")

    # Validate required columns
    required_columns = ['Summary', 'Description', 'Issue key']
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}. Available columns: {list(df.columns)}")

    print(f"Loaded {len(df)} tickets from CSV")
    return df


def parse_markdown_to_graph(text: str) -> nx.DiGraph:
    """
    Parse markdown text into a directed graph structure.

    Graph nodes:
      - "root" (level=0): virtual root node
      - header nodes (level=1-6): markdown headers with metadata
      - text_block nodes: content blocks between headers

    Graph edges:
      - root → header (level 1)
      - header → child_header (nested)
      - header → text_block (content under header)

    Args:
        text: Markdown text to parse

    Returns:
        NetworkX directed graph with hierarchical structure
    """
    if not text or not text.strip():
        graph = nx.DiGraph()
        graph.add_node("root", node_type="root", level=0)
        return graph

    graph = nx.DiGraph()
    graph.add_node("root", node_type="root", level=0)

    # Split text into lines for processing
    lines = text.split('\n')

    # Track current parent at each level (0=root, 1-6=header levels)
    parent_stack = {0: "root"}

    # Find all headers with their positions
    header_pattern = r'^(#{1,6})\s+(.+)$'
    node_counter = 0

    # Track current position in text for extracting text blocks
    current_text_block = []
    current_parent = "root"
    line_idx = 0

    while line_idx < len(lines):
        line = lines[line_idx]
        match = re.match(header_pattern, line)

        if match:
            # Save any accumulated text block before this header
            if current_text_block:
                text_content = '\n'.join(current_text_block).strip()
                if text_content:
                    text_node_id = f"text_{node_counter}"
                    node_counter += 1
                    graph.add_node(text_node_id, node_type="text_block", content=text_content)
                    graph.add_edge(current_parent, text_node_id)
                current_text_block = []

            # Process header
            header_marks = match.group(1)
            header_text = match.group(2).strip()
            level = len(header_marks)
            full_header = f"{header_marks} {header_text}"

            # Create header node
            header_node_id = f"header_{node_counter}"
            node_counter += 1
            graph.add_node(header_node_id, node_type="header", level=level, text=full_header)

            # Find parent: closest header at level-1, or root if level=1
            parent_level = level - 1
            while parent_level >= 0:
                if parent_level in parent_stack:
                    parent = parent_stack[parent_level]
                    break
                parent_level -= 1
            else:
                parent = "root"

            # Add edge from parent to this header
            graph.add_edge(parent, header_node_id)

            # Update parent stack: this header is now the parent for its level
            parent_stack[level] = header_node_id

            # Remove any deeper levels from stack
            parent_stack = {k: v for k, v in parent_stack.items() if k <= level}

            # This header is now the current parent for text blocks
            current_parent = header_node_id

        else:
            # Accumulate text line
            current_text_block.append(line)

        line_idx += 1

    # Process any remaining text block
    if current_text_block:
        text_content = '\n'.join(current_text_block).strip()
        if text_content:
            text_node_id = f"text_{node_counter}"
            graph.add_node(text_node_id, node_type="text_block", content=text_content)
            graph.add_edge(current_parent, text_node_id)

    return graph


def get_header_path_to_node(graph: nx.DiGraph, node_id: str) -> List[str]:
    """
    Extract full header path from root to a given node.

    Args:
        graph: NetworkX directed graph from parse_markdown_to_graph
        node_id: Target node ID

    Returns:
        List of header texts in order from root to node (excludes root and text node)
    """
    if node_id not in graph:
        return []

    try:
        # Find path from root to target node
        path = nx.shortest_path(graph, "root", node_id)
    except nx.NetworkXNoPath:
        return []

    # Extract header texts from path (skip root, exclude target if it's a text_block)
    header_path = []
    for node in path[1:]:  # Skip root
        node_data = graph.nodes[node]
        if node_data.get('node_type') == 'header':
            header_path.append(node_data['text'])

    return header_path


def detect_highest_header_level(text: str) -> Optional[int]:
    """
    Detect the highest (minimum #) markdown header level in text.

    Returns:
        Integer (1-6) representing the minimum header level, or None if no headers found.
    """
    if not text:
        return None

    header_pattern = r'^(#{1,6})\s+.+'
    matches = re.findall(header_pattern, text, re.MULTILINE)

    if not matches:
        return None

    # Return minimum number of #'s (highest level)
    return min(len(match) for match in matches)


def extract_sections(text: str, header_level: int) -> List[Dict[str, str]]:
    """
    Split text at specific header level to create sections.

    Args:
        text: Markdown text to split
        header_level: Header level (1-6) to split on

    Returns:
        List of dicts with 'header' and 'content' keys
    """
    if not text:
        return []

    # Pattern to match specific header level
    header_pattern = rf'^(#{{{header_level}}}\s+.+)$'

    # Split on the pattern
    parts = re.split(header_pattern, text, flags=re.MULTILINE)

    sections = []

    # Handle preamble (text before first header)
    if parts[0].strip():
        sections.append({
            'header': None,
            'content': parts[0].strip()
        })

    # Process header + content pairs
    for i in range(1, len(parts), 2):
        if i + 1 < len(parts):
            sections.append({
                'header': parts[i].strip(),
                'content': parts[i + 1].strip()
            })
        else:
            # Header with no content
            sections.append({
                'header': parts[i].strip(),
                'content': ''
            })

    return sections


def split_by_double_linebreak(text: str) -> List[str]:
    """
    Split text on double linebreak pattern (2+ newlines with optional whitespace).

    Returns:
        List of non-empty text blocks
    """
    if not text:
        return []

    # Split on 2+ newlines with optional whitespace
    blocks = re.split(r'\n\s*\n', text)

    # Strip and filter empty strings
    return [block.strip() for block in blocks if block.strip()]


def chunk_text_with_overlap(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Chunk text with overlap if it exceeds size limit.

    Args:
        text: Text to chunk
        size: Maximum chunk size
        overlap: Number of overlapping characters between chunks

    Returns:
        List of text chunks
    """
    if not text:
        return []

    if len(text) <= size:
        return [text]

    if overlap >= size:
        raise ValueError(f"Overlap ({overlap}) must be less than chunk size ({size})")

    chunks = []
    start = 0

    while start < len(text):
        end = start + size
        chunks.append(text[start:end])

        # Move start forward by (size - overlap)
        start += (size - overlap)

    return chunks


def process_description(description: str) -> List[Dict[str, any]]:
    """
    Process description text into structured chunks using graph-based approach.

    Returns:
        List of dicts with: content (full path + text), header_path (list),
        header_path_string (joined), header_level, block_index, sub_chunk_index
    """
    if not description or not description.strip():
        return []

    # Step 1: Parse markdown into graph
    graph = parse_markdown_to_graph(description)

    # Step 2: Find all text_block nodes
    text_nodes = [node for node, data in graph.nodes(data=True)
                  if data.get('node_type') == 'text_block']

    if not text_nodes:
        return []

    results = []
    block_index = 0

    # Step 3: Process each text block
    for text_node_id in text_nodes:
        text_content = graph.nodes[text_node_id]['content']

        # Get full header path to this text block
        header_path = get_header_path_to_node(graph, text_node_id)

        # Build metadata
        if header_path:
            header_path_string = " → ".join([h.lstrip('#').strip() for h in header_path])
            header_level = len(header_path)
            header_prefix = "\n\n".join(header_path) + "\n\n"
        else:
            # Text block with no headers (preamble)
            header_path_string = "None"
            header_level = 0
            header_prefix = ""

        # Step 4: Check if we need to chunk the text content
        if len(text_content) > (CHUNK_SIZE - len(header_prefix)):
            # Need to chunk the text content
            available_size = CHUNK_SIZE - len(header_prefix)
            if available_size < 100:  # If header is too long, chunk without prefix
                text_chunks = chunk_text_with_overlap(text_content, CHUNK_SIZE, CHUNK_OVERLAP)
                # For first chunk, try to include header if possible
                chunks = []
                for i, text_chunk in enumerate(text_chunks):
                    if i == 0 and len(header_prefix + text_chunk) <= CHUNK_SIZE:
                        chunks.append(header_prefix + text_chunk)
                    else:
                        chunks.append(text_chunk)
            else:
                # Chunk text content to fit with header prefix
                text_chunks = chunk_text_with_overlap(text_content, available_size, min(CHUNK_OVERLAP, available_size // 2))
                # Add header prefix to each chunk
                chunks = [header_prefix + text_chunk for text_chunk in text_chunks]
        else:
            # No chunking needed
            chunks = [header_prefix + text_content]

        # Create result dicts for each chunk
        for sub_chunk_index, chunk in enumerate(chunks):
            results.append({
                'content': chunk,
                'header_path': header_path,
                'header_path_string': header_path_string,
                'header_level': header_level,
                'block_index': block_index,
                'sub_chunk_index': sub_chunk_index
            })

        block_index += 1

    return results


def create_title_document(row: pd.Series) -> Document:
    """Create a Document from ticket Summary."""
    metadata = {
        'issue_key': row.get('Issue key', ''),
        'source_type': 'title',
        'summary': row.get('Summary', ''),
        'full_description': str(row.get('Description', '')) if pd.notna(row.get('Description')) else '',
    }

    # Add optional metadata fields if they exist
    optional_fields = ['Status', 'Priority', 'Issue Type', 'Project key', 'Created', 'Updated']
    for field in optional_fields:
        if field in row and pd.notna(row[field]):
            metadata[field.lower().replace(' ', '_')] = str(row[field])

    return Document(
        page_content=row.get('Summary', ''),
        metadata=metadata
    )


def create_description_documents(row: pd.Series) -> List[Document]:
    """Create Documents from ticket Description with full header path metadata."""
    description = row.get('Description', '')

    if not description or pd.isna(description):
        return []

    chunks = process_description(str(description))
    documents = []

    for chunk in chunks:
        metadata = {
            'issue_key': row.get('Issue key', ''),
            'source_type': 'description',
            'summary': row.get('Summary', ''),
            'full_description': str(description),
            'header_path': chunk['header_path'],
            'header_path_string': chunk['header_path_string'],
            'header_level': chunk['header_level'],
            'block_index': chunk['block_index'],
            'chunk_id': f"{row.get('Issue key', '')}_desc_{chunk['block_index']}_{chunk['sub_chunk_index']}",
        }

        # Add optional metadata fields
        optional_fields = ['Status', 'Priority', 'Issue Type', 'Project key', 'Created', 'Updated']
        for field in optional_fields:
            if field in row and pd.notna(row[field]):
                metadata[field.lower().replace(' ', '_')] = str(row[field])

        documents.append(Document(
            page_content=chunk['content'],
            metadata=metadata
        ))

    return documents


def prepare_all_documents(df: pd.DataFrame) -> List[Document]:
    """Prepare all documents from DataFrame."""
    all_documents = []

    print(f"\nProcessing {len(df)} tickets...")

    for idx, row in df.iterrows():
        # Create title document
        title_doc = create_title_document(row)
        all_documents.append(title_doc)

        # Create description documents
        desc_docs = create_description_documents(row)
        all_documents.extend(desc_docs)

        if (idx + 1) % 10 == 0:
            print(f"Processed {idx + 1}/{len(df)} tickets ({len(all_documents)} documents so far)")

    print(f"\nTotal documents created: {len(all_documents)}")
    return all_documents


def setup_mongodb_connection(mongo_url: str) -> MongoClient:
    """Setup MongoDB connection with proper TLS configuration."""
    try:
        client = MongoClient(mongo_url, tlsCAFile=certifi.where())
        # Test connection
        client.admin.command('ping')
        print("Successfully connected to MongoDB")
        return client
    except Exception as e:
        raise ConnectionError(f"Failed to connect to MongoDB: {e}")


def setup_mongodb_collection(client: MongoClient, db_name: str, collection_name: str, clear: bool = False):
    """Get or create MongoDB collection, optionally clearing existing data."""
    db = client[db_name]
    collection = db[collection_name]

    if clear:
        doc_count = collection.count_documents({})
        if doc_count > 0:
            print(f"Clearing {doc_count} existing documents from collection...")
            collection.delete_many({})
            print("Collection cleared")
    else:
        doc_count = collection.count_documents({})
        if doc_count > 0:
            print(f"Collection already contains {doc_count} documents")

    return collection


def ingest_to_mongodb(documents: List[Document], mongo_url: str, openai_key: str, max_retries: int = 3, batch_size: int = 50):
    """Generate embeddings and store documents in MongoDB with retry logic and token tracking."""
    from openai import OpenAI

    openai_client = OpenAI(api_key=openai_key)

    # Setup MongoDB connection
    client = MongoClient(mongo_url, tlsCAFile=certifi.where())
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]

    print(f"\nGenerating embeddings and storing {len(documents)} documents...")
    print(f"Processing in batches of {batch_size} documents...")
    print("Tracking OpenAI token usage...\n")

    total_tokens = 0
    total_docs_processed = 0

    # Process documents in batches
    for batch_start in range(0, len(documents), batch_size):
        batch_end = min(batch_start + batch_size, len(documents))
        batch_docs = documents[batch_start:batch_end]

        # Extract texts for embedding
        texts = [doc.page_content for doc in batch_docs]

        for attempt in range(max_retries):
            try:
                # Generate embeddings with OpenAI API
                response = openai_client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=texts
                )

                # Track token usage
                batch_tokens = response.usage.total_tokens
                total_tokens += batch_tokens
                total_docs_processed += len(batch_docs)

                # Create documents with embeddings
                docs_to_insert = []
                for i, doc in enumerate(batch_docs):
                    doc_dict = {
                        'text': doc.page_content,
                        'embedding': response.data[i].embedding,
                        **doc.metadata
                    }
                    docs_to_insert.append(doc_dict)

                # Insert into MongoDB
                collection.insert_many(docs_to_insert)

                # Print progress with token usage
                print(f"✓ Processed batch {batch_start+1}-{batch_end}/{len(documents)} documents")
                print(f"  Batch tokens: {batch_tokens:,} | Cumulative tokens: {total_tokens:,}")
                print(f"  Average: {total_tokens/total_docs_processed:.1f} tokens/doc\n")

                break  # Success, move to next batch

            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    if attempt < max_retries - 1:
                        wait_time = (2 ** attempt) * 5
                        print(f"  Rate limit hit. Waiting {wait_time}s before retry {attempt + 2}/{max_retries}...")
                        time.sleep(wait_time)
                    else:
                        raise Exception(f"Failed after {max_retries} attempts due to rate limiting: {e}")
                else:
                    raise Exception(f"Failed to process batch: {e}")

    print(f"\n{'='*80}")
    print(f"EMBEDDING STATISTICS")
    print(f"{'='*80}")
    print(f"Total documents processed: {total_docs_processed:,}")
    print(f"Total tokens consumed: {total_tokens:,}")
    print(f"Average tokens per document: {total_tokens/total_docs_processed:.1f}")
    print(f"Estimated cost (text-embedding-3-small @ $0.00002/1K tokens): ${(total_tokens/1000)*0.00002:.4f}")
    print(f"{'='*80}\n")

    print(f"Successfully ingested {len(documents)} documents to MongoDB")

    # Return a vector store instance for compatibility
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


def preview_documents(documents: List[Document], preview_count: int = 5):
    """Display preview of documents for dry-run mode."""
    print("\n" + "="*80)
    print("DOCUMENT PREVIEW (DRY RUN MODE)")
    print("="*80)

    print(f"\nShowing first {min(preview_count, len(documents))} of {len(documents)} documents:\n")

    for i, doc in enumerate(documents[:preview_count], 1):
        print(f"{'─'*80}")
        print(f"Document {i}")
        print(f"{'─'*80}")

        # Display metadata
        print("Metadata:")
        for key, value in sorted(doc.metadata.items()):
            print(f"  {key}: {value}")

        # Display content (truncated if too long)
        content = doc.page_content
        if len(content) > 200:
            print(f"\nContent ({len(content)} chars):")
            print(f"  {content[:200]}...")
        else:
            print(f"\nContent ({len(content)} chars):")
            print(f"  {content}")
        print()

    # Statistics by source type
    print("="*80)
    print("DOCUMENT STATISTICS")
    print("="*80)

    title_docs = [d for d in documents if d.metadata['source_type'] == 'title']
    desc_docs = [d for d in documents if d.metadata['source_type'] == 'description']

    print(f"\nTotal documents: {len(documents)}")
    print(f"  - Title documents: {len(title_docs)}")
    print(f"  - Description documents: {len(desc_docs)}")

    # Group by issue key
    from collections import defaultdict
    by_issue = defaultdict(list)
    for doc in documents:
        by_issue[doc.metadata['issue_key']].append(doc)

    print(f"\nDocuments per ticket:")
    for issue_key in sorted(by_issue.keys()):
        issue_docs = by_issue[issue_key]
        title_count = sum(1 for d in issue_docs if d.metadata['source_type'] == 'title')
        desc_count = sum(1 for d in issue_docs if d.metadata['source_type'] == 'description')
        print(f"  {issue_key}: {len(issue_docs)} total ({title_count} title, {desc_count} description)")

    # Content length statistics
    lengths = [len(d.page_content) for d in documents]
    print(f"\nContent length statistics:")
    print(f"  Min: {min(lengths)} chars")
    print(f"  Max: {max(lengths)} chars")
    print(f"  Average: {sum(lengths)/len(lengths):.1f} chars")

    # Metadata fields present
    all_metadata_keys = set()
    for doc in documents:
        all_metadata_keys.update(doc.metadata.keys())

    print(f"\nMetadata fields present:")
    for key in sorted(all_metadata_keys):
        count = sum(1 for d in documents if key in d.metadata)
        print(f"  {key}: {count}/{len(documents)} docs")

    print("\n" + "="*80)
    print("DRY RUN COMPLETE - No data sent to OpenAI or MongoDB")
    print("="*80 + "\n")


def print_index_instructions():
    """Print instructions for creating the MongoDB Atlas vector search index."""
    print("\n" + "="*80)
    print("IMPORTANT: MongoDB Atlas Vector Search Index Setup")
    print("="*80)
    print("\nYou must create a vector search index in MongoDB Atlas UI:")
    print(f"  1. Navigate to Database > Search > Create Search Index")
    print(f"  2. Select 'JSON Editor'")
    print(f"  3. Database: {DB_NAME}")
    print(f"  4. Collection: {COLLECTION_NAME}")
    print(f"  5. Index Name: {INDEX_NAME}")
    print(f"  6. Use this configuration:\n")

    index_config = """{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 1536,
      "similarity": "cosine"
    },
    {
      "type": "filter",
      "path": "source_type"
    },
    {
      "type": "filter",
      "path": "issue_key"
    },
    {
      "type": "filter",
      "path": "issue_type"
    },
    {
      "type": "filter",
      "path": "project_key"
    }
  ]
}"""
    print(index_config)
    print("\n" + "="*80 + "\n")


def main():
    """Main ingestion pipeline."""
    parser = argparse.ArgumentParser(
        description='Ingest Jira CSV export into MongoDB Atlas with embeddings'
    )
    parser.add_argument('csv_path', help='Path to Jira CSV export file')
    parser.add_argument('--clear', action='store_true', help='Clear existing data in collection')
    parser.add_argument('--dry-run', action='store_true',
                       help='Preview documents without calling OpenAI or MongoDB')
    parser.add_argument('--preview', type=int, default=5, metavar='N',
                       help='Number of documents to preview in dry-run mode (default: 5)')
    parser.add_argument('--limit', type=int, metavar='N',
                       help='Only process first N tickets from CSV')

    args = parser.parse_args()

    try:
        # Step 1: Load CSV (skip environment in dry-run mode)
        if not args.dry_run:
            print("Loading environment variables...")
            mongo_url, openai_key = load_environment()

        # Step 2: Load CSV
        print(f"\nLoading CSV from: {args.csv_path}")
        df = load_jira_csv(args.csv_path)

        # Limit tickets if requested
        if args.limit:
            original_count = len(df)
            df = df.head(args.limit)
            print(f"Limited to first {args.limit} of {original_count} tickets")

        # Step 3: Prepare documents
        documents = prepare_all_documents(df)

        if not documents:
            print("No documents to ingest. Exiting.")
            return

        # DRY RUN MODE
        if args.dry_run:
            preview_documents(documents, args.preview)
            return

        # NORMAL MODE - Continue with ingestion
        # Step 4: Setup MongoDB
        print("\nConnecting to MongoDB...")
        client = setup_mongodb_connection(mongo_url)
        collection = setup_mongodb_collection(client, DB_NAME, COLLECTION_NAME, args.clear)

        # Step 5: Ingest documents
        ingest_to_mongodb(documents, mongo_url, openai_key)

        # Step 6: Verify
        final_count = collection.count_documents({})
        print(f"\nVerification: Collection now contains {final_count} documents")

        # Step 7: Print index setup instructions
        print_index_instructions()

        print("Ingestion completed successfully!")

    except KeyboardInterrupt:
        print("\n\nIngestion cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
