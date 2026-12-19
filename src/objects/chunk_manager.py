import hashlib
import json
import shutil
from pathlib import Path
from typing import List

from tqdm import tqdm

from .chunk import Chunk
from .document import Document
from .json_utils import (
    save_chunks_by_file,
    save_tokens_to_json,
)
from .token import Token
from .tokenizer import Tokenizer


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate_manifest(manifest: dict) -> None:
    """Validate the structure and values of the index manifest."""
    if not isinstance(manifest, dict):
        raise RuntimeError("Manifest must be a dictionary.")

    if set(manifest.keys()) != {"chunk_size", "overlap", "files"}:
        raise RuntimeError("Invalid keys in manifest file.")

    if type(manifest["chunk_size"]) is not int:
        raise RuntimeError("Invalid chunk size type in manifest file.")

    if type(manifest["overlap"]) is not int:
        raise RuntimeError("Invalid overlap type in manifest file.")

    if manifest["chunk_size"] <= 0:
        raise RuntimeError("Chunk size must be greater than zero.")

    if manifest["overlap"] < 0:
        raise RuntimeError("Overlap cannot be negative.")

    if manifest["overlap"] >= manifest["chunk_size"]:
        raise RuntimeError("Overlap must be smaller than chunk size.")

    if not isinstance(manifest["files"], dict):
        raise RuntimeError("Invalid files dictionary in manifest file.")

    for path, checksum in manifest["files"].items():
        if not isinstance(path, str) or not path.strip():
            raise RuntimeError("Invalid file path in manifest file.")

        if "\x00" in path:
            raise RuntimeError(f"Invalid file path: {path!r}")

        if not isinstance(checksum, str) or not checksum.strip():
            raise RuntimeError(f"Invalid checksum for file: {path}")

def files_to_chunks(chunk_size: int, overlap: int, directory: str) -> List[Chunk]:
    corpus_dir = Path(directory)
    chunks_dir = Path("data/processed/chunks")
    manifest_path = Path("data/processed/index_manifest.json")
    previous_chunks = Chunk.from_json() if chunks_dir.is_dir() else []
    try:
        if manifest_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
            validate_manifest(manifest)
            previous_files = manifest.get("files", {})
        else:
            manifest = {}
            previous_files = {}

        current_files = sorted(
            path for path in corpus_dir.rglob("*") if path.is_file()
        )
        current_hashes = {
            path.as_posix(): file_hash(path) for path in current_files
        }
        settings_changed = (
            manifest.get("chunk_size") != chunk_size
            or manifest.get("overlap") != overlap
        )
        changed_paths = {
            path
            for path, path_hash in current_hashes.items()
            if settings_changed or previous_files.get(path) != path_hash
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
                with Path(source_path).open("r", encoding="utf-8", newline="") as file:
                    file_contents[source_path] = file.read()
            chunk.content = file_contents[source_path][chunk.start:chunk.end]

        files_to_chunk = [
            path for path in current_files if path.as_posix() in changed_paths
        ]
        for path in tqdm(
            files_to_chunk,
            desc="Chunking changed files",
            unit=" file",
        ):
            chunks_added = Document(path, chunk_size, overlap).chunks
            for chunk in chunks_added:
                chunk.changed = True
            chunks.extend(chunks_added)
        return chunks
    except json.decoder.JSONDecodeError as error:
        raise RuntimeError ("Error while reading JSON.") from error


def set_tokens(tokens: List[Token], chunks: List[Chunk]) -> None:
    for chunk in tqdm(
        chunks,
        desc="Adding token data",
        unit=" chunk",
    ):
        chunk.set_tokens(tokens)


def save_index_manifest(
    chunk_size: int,
    overlap: int,
    raw_dir: Path,
    directory: Path,
) -> None:
    files = {
        file.as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(raw_dir.rglob("*"))
        if file.is_file()
    }
    index_manifest = {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "files": files,
    }
    with (directory / "index_manifest.json").open("w", encoding="utf-8") as file:
        json.dump(index_manifest, file, ensure_ascii=False, indent=4)


def index(max_chunk_size: int = 2000) -> None:
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = min(int(max_chunk_size), 2000)
    if int(max_chunk_size) > 2000:
        print("Max chunk size lowered to 2000")

    overlap = max(int(chunk_size / 4), 1)
    try:
        chunks = files_to_chunks(min(chunk_size, 2000), overlap, "data/raw")
        tokens = Tokenizer.count_each_token(chunks)
        set_tokens(tokens, [chunk for chunk in chunks if chunk.changed])
        save_tokens_to_json(tokens, str(processed_dir / "tokens.json"))
        save_chunks_by_file(chunks, str(processed_dir / "chunks"))
        save_index_manifest(chunk_size, overlap, Path("data/raw"), processed_dir)
    except RuntimeError as e:
        reindex(chunk_size, e)


def reindex(max_chunk_size: int, e: RuntimeError) -> None:
    """Delete the processed index and rebuild it from data/raw."""
    processed_dir = Path("data/processed")
    if processed_dir.is_symlink():
        processed_dir.unlink()
    elif processed_dir.is_dir():
        shutil.rmtree(processed_dir)
    elif processed_dir.exists():
        processed_dir.unlink()

    print(e, 'Removed "data/processed". Rebuilding the index...')
    index(max_chunk_size)