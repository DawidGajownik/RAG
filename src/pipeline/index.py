"""Build, update, and persist the search index."""

from pathlib import Path

from ..extras import Vector
from ..utils import (
    save_tokens_to_json,
    save_chunks_by_file,
    save_index_manifest
)
from ..tools import (
    Tokenizer,
    Chunker
)


def index(max_chunk_size: int = 2000, link: str | None = None) -> None:
    """Making chunks, tokens and saving files hash."""
    if link:
        Chunker.delete_all()
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = min(int(max_chunk_size), 2000)
    if int(max_chunk_size) > 2000:
        print("Max chunk size lowered to 2000")
    overlap = max(int(chunk_size / 4), 1)
    try:
        chunks = Chunker.get_all_chunks(min(chunk_size, 2000), overlap, link)
        tokens = Tokenizer.count_each_token(chunks)
        Vector.index(chunks)
        Chunker.set_tokens(
            tokens, [chunk for chunk in chunks if chunk.changed]
        )
        save_tokens_to_json(tokens, str(processed_dir / "tokens.json"))
        save_chunks_by_file(chunks, str(processed_dir / "chunks"))
        save_index_manifest(chunk_size, overlap, link, processed_dir)
    except Exception as e:
        reindex(chunk_size, e)


def reindex(max_chunk_size: int, e: Exception) -> None:
    """Delete the processed index and rebuild it from data/raw."""
    Chunker.delete_all()
    print(e, 'Removed "data/processed". Rebuilding the index...')
    index(max_chunk_size)
