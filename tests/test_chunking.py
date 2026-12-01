from pathlib import Path
import pytest
from src.ingestion.chunking import clean_text, chunk_text, create_chunks
from src.ingestion.loaders import LoadedDocument

def test_clean_text_normalizes_spaces_and_blank_lines():
    assert clean_text("  hello\tworld\n\n\n next ") == "hello world\n\nnext"

def test_chunk_text_preserves_overlap():
    assert chunk_text("one two three four five six", 4, 1) == ["one two three four", "four five six"]

def test_invalid_chunk_settings_raise_value_error():
    with pytest.raises(ValueError): chunk_text("text", 0)
    with pytest.raises(ValueError): chunk_text("text", 4, 4)

def test_create_chunks_preserves_source_metadata():
    source = LoadedDocument("one two three four five six seven eight", {"document_id": "guide", "page_number": 3})
    chunks = create_chunks([source], 4, 1)
    assert len(chunks) == 3
    assert all(c.metadata["document_id"] == "guide" for c in chunks)
    assert all(c.metadata["page_number"] == 3 for c in chunks)
    assert chunks[1].metadata["chunk_index"] == 1

