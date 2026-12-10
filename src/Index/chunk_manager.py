from pathlib import Path
from typing import List

from Index.chunk import Chunk
from Index.document import Document
from Index.json_utils import JsonUtils
from Index.token import Token


class ChunkManager:
    @classmethod
    def files_to_chunks(cls, chunk_size: int, overlap: int, directory: str) -> List[Chunk]:
        chunks: list[Chunk] = []
        corpus_dir = Path(directory)
        files = [p for p in corpus_dir.rglob("*") if p.is_file()]
        documents = []

        for file in files:
            doc = Document(file, chunk_size, overlap)
            documents.append(doc)
        for doc in documents:
            chunks.extend(doc.chunks)
        return chunks

    @classmethod
    def set_tokens(cls, tokens: List[Token], chunks: List[Chunk]):
        for chunk in chunks:
            chunk.set_tokens(tokens)

    @classmethod
    def add_content_checked(cls, chunks: List[Chunk]):

        for chunk in chunks:
            with chunk.path.open("r", encoding="utf-8", newline="") as f:
                txt = f.read()[chunk.start:chunk.end]
                chunk.set_content_checked(txt)

        JsonUtils.save_dict_to_json(chunks, "chunks.json")