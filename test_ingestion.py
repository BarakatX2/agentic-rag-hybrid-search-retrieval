#!/usr/bin/env python3
"""
Unit tests for ingestion.py graph-based markdown processing functions
"""

import networkx as nx
from ingestion import (
    parse_markdown_to_graph,
    get_header_path_to_node,
    split_by_double_linebreak,
    chunk_text_with_overlap,
    process_description
)


def test_parse_markdown_to_graph_basic():
    """Test basic graph parsing."""
    text = """# Main Header

Some intro text.

## Section 1

Section 1 content.

## Section 2

Section 2 content.
"""
    graph = parse_markdown_to_graph(text)

    # Check that root exists
    assert "root" in graph
    assert graph.nodes["root"]["node_type"] == "root"

    # Check that we have header nodes
    header_nodes = [n for n, d in graph.nodes(data=True) if d.get('node_type') == 'header']
    assert len(header_nodes) == 3  # Main, Section 1, Section 2

    # Check that we have text nodes
    text_nodes = [n for n, d in graph.nodes(data=True) if d.get('node_type') == 'text_block']
    assert len(text_nodes) == 3  # Intro, Section 1 content, Section 2 content

    print("✓ Basic graph parsing tests passed")


def test_parse_markdown_to_graph_nested():
    """Test nested header parsing."""
    text = """# Level 1

Text at level 1.

## Level 2

Text at level 2.

### Level 3

Text at level 3.
"""
    graph = parse_markdown_to_graph(text)

    # Find header nodes by level
    level1_nodes = [n for n, d in graph.nodes(data=True)
                    if d.get('node_type') == 'header' and d.get('level') == 1]
    level2_nodes = [n for n, d in graph.nodes(data=True)
                    if d.get('node_type') == 'header' and d.get('level') == 2]
    level3_nodes = [n for n, d in graph.nodes(data=True)
                    if d.get('node_type') == 'header' and d.get('level') == 3]

    assert len(level1_nodes) == 1
    assert len(level2_nodes) == 1
    assert len(level3_nodes) == 1

    # Verify hierarchy: root -> level1 -> level2 -> level3
    level1 = level1_nodes[0]
    level2 = level2_nodes[0]
    level3 = level3_nodes[0]

    assert graph.has_edge("root", level1)
    assert graph.has_edge(level1, level2)
    assert graph.has_edge(level2, level3)

    print("✓ Nested header parsing tests passed")


def test_parse_markdown_to_graph_no_headers():
    """Test parsing text with no headers."""
    text = """Just plain text.

Multiple paragraphs.

No headers at all."""

    graph = parse_markdown_to_graph(text)

    # Should have root and one text block
    assert "root" in graph
    text_nodes = [n for n, d in graph.nodes(data=True) if d.get('node_type') == 'text_block']
    assert len(text_nodes) == 1

    # Text should be attached to root
    assert graph.has_edge("root", text_nodes[0])

    print("✓ No headers test passed")


def test_parse_markdown_to_graph_empty():
    """Test parsing empty text."""
    graph = parse_markdown_to_graph("")
    assert "root" in graph
    assert len(graph.nodes) == 1  # Only root

    graph2 = parse_markdown_to_graph(None)
    assert "root" in graph2

    print("✓ Empty text test passed")


def test_parse_markdown_to_graph_header_only():
    """Test headers with no content."""
    text = """## Header 1
## Header 2
## Header 3"""

    graph = parse_markdown_to_graph(text)

    # Should have headers but no text blocks
    header_nodes = [n for n, d in graph.nodes(data=True) if d.get('node_type') == 'header']
    text_nodes = [n for n, d in graph.nodes(data=True) if d.get('node_type') == 'text_block']

    assert len(header_nodes) == 3
    assert len(text_nodes) == 0

    print("✓ Headers only test passed")


def test_get_header_path_to_node():
    """Test header path extraction."""
    text = """# Main

Intro text.

## Sub Section

Sub content.

### Deep Section

Deep content.
"""
    graph = parse_markdown_to_graph(text)

    # Find the text node under Deep Section
    text_nodes = [n for n, d in graph.nodes(data=True) if d.get('node_type') == 'text_block']

    # Get paths for each text node
    for text_node in text_nodes:
        path = get_header_path_to_node(graph, text_node)
        # All should have at least "# Main" in their path
        assert len(path) >= 1
        assert path[0] == "# Main"

    # Find the deep content node specifically
    deep_text_node = None
    for text_node in text_nodes:
        content = graph.nodes[text_node]['content']
        if 'Deep content' in content:
            deep_text_node = text_node
            break

    assert deep_text_node is not None
    path = get_header_path_to_node(graph, deep_text_node)
    assert len(path) == 3
    assert path[0] == "# Main"
    assert path[1] == "## Sub Section"
    assert path[2] == "### Deep Section"

    print("✓ Header path extraction tests passed")


def test_get_header_path_to_node_no_headers():
    """Test path extraction for text with no headers."""
    text = "Just plain text."
    graph = parse_markdown_to_graph(text)

    text_nodes = [n for n, d in graph.nodes(data=True) if d.get('node_type') == 'text_block']
    assert len(text_nodes) == 1

    path = get_header_path_to_node(graph, text_nodes[0])
    assert path == []  # No headers in path

    print("✓ No headers path test passed")


def test_split_by_double_linebreak():
    """Test double linebreak splitting."""
    text = "Block 1\n\nBlock 2\n\n\nBlock 3"
    blocks = split_by_double_linebreak(text)
    assert len(blocks) == 3
    assert blocks[0] == "Block 1"
    assert blocks[1] == "Block 2"
    assert blocks[2] == "Block 3"

    # Single block
    assert split_by_double_linebreak("Single block") == ["Single block"]

    # Empty
    assert split_by_double_linebreak("") == []

    print("✓ Double linebreak splitting tests passed")


def test_chunk_text_with_overlap():
    """Test text chunking with overlap."""
    # Short text - no chunking needed
    short = "Short text"
    assert chunk_text_with_overlap(short, 100, 20) == [short]

    # Long text - needs chunking
    long = "A" * 2500
    chunks = chunk_text_with_overlap(long, 1000, 200)

    assert len(chunks) > 1
    # First chunk should be 1000 chars
    assert len(chunks[0]) == 1000
    # Check overlap exists (last 200 of chunk[0] == first 200 of chunk[1])
    assert chunks[0][-200:] == chunks[1][:200]

    print("✓ Chunking tests passed")


def test_process_description_with_hierarchy():
    """Test full description processing with hierarchy."""
    description = """# Main Features

This is an overview.

## Authentication

### Setup

Install auth library.

Configure middleware.

## Database

Setup connection pool.
"""

    chunks = process_description(description)

    # Should have 3 text blocks: overview, setup content (combined), database
    assert len(chunks) == 3

    # Check structure
    for chunk in chunks:
        assert 'content' in chunk
        assert 'header_path' in chunk
        assert 'header_path_string' in chunk
        assert 'header_level' in chunk
        assert 'block_index' in chunk
        assert 'sub_chunk_index' in chunk

    # Find the "Install auth library" chunk
    install_chunk = None
    for chunk in chunks:
        if 'Install auth library' in chunk['content']:
            install_chunk = chunk
            break

    assert install_chunk is not None
    # Should have full path in content
    assert "# Main Features" in install_chunk['content']
    assert "## Authentication" in install_chunk['content']
    assert "### Setup" in install_chunk['content']

    # Check metadata
    assert len(install_chunk['header_path']) == 3
    assert install_chunk['header_level'] == 3
    assert "Main Features" in install_chunk['header_path_string']
    assert "Authentication" in install_chunk['header_path_string']
    assert "Setup" in install_chunk['header_path_string']

    print("✓ Description processing with hierarchy tests passed")


def test_process_description_no_headers():
    """Test processing text with no headers."""
    description = "Just plain text with no headers."

    chunks = process_description(description)

    assert len(chunks) == 1
    assert chunks[0]['header_path'] == []
    assert chunks[0]['header_path_string'] == "None"
    assert chunks[0]['header_level'] == 0
    assert chunks[0]['content'] == description

    print("✓ No headers processing test passed")


def test_process_description_empty():
    """Test empty description."""
    assert process_description("") == []
    assert process_description(None) == []

    print("✓ Empty description test passed")


def test_process_description_long_content():
    """Test chunking of long content."""
    # Create a description with very long content
    long_text = "A" * 2500
    description = f"""# Header

{long_text}
"""

    chunks = process_description(description)

    # Should be split into multiple chunks
    assert len(chunks) > 1

    # Each chunk should have the header path
    for chunk in chunks:
        assert "# Header" in chunk['content']
        assert len(chunk['content']) <= 1000
        assert chunk['header_level'] == 1

    print("✓ Long content chunking test passed")


def test_process_description_non_sequential_levels():
    """Test handling of non-sequential header levels (e.g., # -> ###)."""
    description = """# Top Level

Top content.

### Skip Level 2

Content under level 3.
"""

    chunks = process_description(description)

    # Find the level 3 chunk
    level3_chunk = None
    for chunk in chunks:
        if 'Skip Level 2' in chunk['content']:
            level3_chunk = chunk
            break

    assert level3_chunk is not None
    # Should have both headers in path even though level 2 was skipped
    assert len(level3_chunk['header_path']) == 2
    assert level3_chunk['header_path'][0] == "# Top Level"
    assert level3_chunk['header_path'][1] == "### Skip Level 2"

    print("✓ Non-sequential header levels test passed")


def run_all_tests():
    """Run all tests."""
    print("\nRunning graph-based ingestion.py unit tests...\n")

    test_parse_markdown_to_graph_basic()
    test_parse_markdown_to_graph_nested()
    test_parse_markdown_to_graph_no_headers()
    test_parse_markdown_to_graph_empty()
    test_parse_markdown_to_graph_header_only()
    test_get_header_path_to_node()
    test_get_header_path_to_node_no_headers()
    test_split_by_double_linebreak()
    test_chunk_text_with_overlap()
    test_process_description_with_hierarchy()
    test_process_description_no_headers()
    test_process_description_empty()
    test_process_description_long_content()
    test_process_description_non_sequential_levels()

    print("\n✅ All tests passed!\n")


if __name__ == "__main__":
    run_all_tests()
