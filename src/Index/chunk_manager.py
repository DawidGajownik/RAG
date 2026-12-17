import hashlib
import json
from pathlib import Path
from typing import List

from Index.chunk import Chunk
from Index.document import Document
from Index.json_utils import JsonUtils
from Index.token import Token
from tqdm import tqdm


class ChunkManager:

    @classmethod
    def file_hash(cls, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def files_to_chunks(cls, chunk_size: int, overlap: int, directory: str) -> List[Chunk]:
        corpus_dir = Path(directory)
        chunks_dir = Path("data/processed/chunks")
        manifest_path = Path("data/processed/index_manifest.json")
        previous_chunks = Chunk.from_json() if chunks_dir.is_dir() else []
        if manifest_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
            previous_files = manifest.get("files", {})
        else:
            manifest = {}
            previous_files = {}

        current_files = sorted(
            path for path in corpus_dir.rglob("*") if path.is_file()
        )
        current_hashes = {
            path.as_posix(): cls.file_hash(path) for path in current_files
        }

        settings_changed = (
            manifest.get("chunk_size") != chunk_size
            or manifest.get("overlap") != overlap
        )
        changed_paths = {
            path
            for path, file_hash in current_hashes.items()
            if settings_changed or previous_files.get(path) != file_hash
        }

        unchanged_paths = set(current_hashes) - changed_paths
        chunks = [
            chunk
            for chunk in previous_chunks
            if chunk.path.as_posix() in unchanged_paths
        ]

        file_contents: dict[str, str] = {}
        for chunk in chunks:
            source_path = chunk.path.as_posix()
            if source_path not in file_contents:
                with Path(source_path).open(
                        "r", encoding="utf-8", newline=""
                ) as file:
                    file_contents[source_path] = file.read()
            chunk.content = file_contents[source_path][chunk.start:chunk.end]

        files_to_chunk = [
            path for path in current_files if path.as_posix() in changed_paths
        ]
        for path in tqdm(files_to_chunk, desc="Chunking changed files", unit="file"):
            chunks.extend(Document(path, chunk_size, overlap).chunks)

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