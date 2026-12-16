from pathlib import Path
from typing import List

from Index.chunk import Chunk
from Index.document import Document
from Index.json_utils import JsonUtils
from Index.token import Token
from tqdm import tqdm


class ChunkManager:
    @classmethod
    def files_to_chunks(cls, chunk_size: int, overlap: int, directory: str) -> List[Chunk]:
        chunks: list[Chunk] = []
        corpus_dir = Path(directory)
        files = [p for p in corpus_dir.rglob("*") if p.is_file()]

        for file in tqdm(files, desc="Chunking files", unit="file"):
            doc = Document(file, chunk_size, overlap)
            chunks.extend(doc.chunks)
        return chunks

    @classmethod
    def set_tokens(cls, tokens: List[Token], chunks: List[Chunk]):
        for chunk in tqdm(chunks, desc="Adding token data", unit="chunk"):
            chunk.set_tokens(tokens)

    @classmethod
    def add_content_checked(cls, chunks: List[Chunk]):

        for chunk in chunks:
            with chunk.path.open("r", encoding="utf-8", newline="") as f:
                txt = f.read()[chunk.start:chunk.end]
                chunk.set_content_checked(txt)

        JsonUtils.save_chunks_to_json(chunks, "chunks.json")