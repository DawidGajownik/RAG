import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from typing import List, Tuple, Dict

import requests
from tqdm import tqdm
from .chunk import Chunk
from .document import Document
from .json_utils import (
    save_chunks_by_file,
    save_tokens_to_json,
    save_index_manifest
)
from .token import Token
from .tokenizer import Tokenizer


def __file_hash(path: Path) -> str:
    """File hash :)"""
    return hashlib.sha256(path.read_bytes()).hexdigest()

def __validate_manifest(manifest: dict) -> None:
    """Validate the structure and values of the index manifest."""
    if not isinstance(manifest, dict):
        raise RuntimeError("Manifest must be a dictionary.")

    if set(manifest.keys()) != {"chunk_size", "overlap", "files", "github"}:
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

def __read_manifest() -> Tuple[Dict, Dict]:
    """Reads manifest file (json file with listed all chunked previously files with hashes"""
    manifest_path = Path("data/processed/index_manifest.json")
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        __validate_manifest(manifest)
        previous_files = manifest.get("files", {})
    else:
        manifest = {}
        previous_files = {}
    return manifest, previous_files

def __download_repository(link: str) -> Path:
    zip_url = link.rstrip("/").removesuffix(".git") + "/archive/HEAD.zip"
    response = requests.get(zip_url, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall("data/downloaded")
    return Path("data/downloaded")

def __read_source(link: str | None) -> List[Path]:
    """Reads folder with source files and returns list of paths."""
    source_dir = Path("data/raw") if not link else __download_repository(link)
    return sorted(
            path for path in source_dir.rglob("*") if path.is_file()
        )

def __set_hashes(
        current_files: List[Path]
) -> Dict:
    """Returns hashes for all source files."""
    return {path.as_posix(): __file_hash(path) for path in current_files}

def __settings_changed(
    manifest: Dict,
    chunk_size: int,
    overlap: int,
) -> bool:
    """Checks if the chunking settings were changed."""
    return (
            manifest.get("chunk_size") != chunk_size
            or manifest.get("overlap") != overlap)

def __get_paths_to_change(
        current_hashes: dict[str, str],
        previous_files: dict[str, str],
        settings_changed: bool,
) -> set[str]:
    """If chunking settings weren't changed, returns list of changed files, if they were, returns list of all files"""
    return {
            path
            for path, path_hash in current_hashes.items()
            if settings_changed or previous_files.get(path) != path_hash
        }

def __set_content_to_chunks_objects(
        chunks: List[Chunk]
) -> List[Chunk]:
    """Reading content for all unchanged chunks, and setting it to chunk objects."""
    file_contents: dict[str, str] = {}
    for chunk in chunks:
        source_path = chunk.path.as_posix()
        if source_path not in file_contents:
            with Path(source_path).open("r", encoding="utf-8", newline="") as file:
                file_contents[source_path] = file.read()
        chunk.content = file_contents[source_path][chunk.start:chunk.end]
    return chunks

def __get_unchanged_chunks(
    previous_chunks: List[Chunk],
    unchanged_paths: set[str],
) -> List[Chunk]:
    """Returns list of chunks of unchanged files."""
    chunks = [
            chunk
            for chunk in previous_chunks
            if chunk.path.as_posix() in unchanged_paths
        ]
    return __set_content_to_chunks_objects(chunks)

def __chunk_changed_files(
        chunks: List[Chunk],
        files_to_chunk: List[Path],
        chunk_size: int,
        overlap: int
) -> List[Chunk]:
    """Chunks changed files, and sets them '.changed' property"""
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


def __get_all_chunks(
        chunk_size: int,
        overlap: int,
        link: str | None
) -> List[Chunk]:
    """Cutting files content and converting them to Chunk objects."""
    chunks_dir = Path("data/processed/chunks")
    previous_chunks = Chunk.from_json() if chunks_dir.is_dir() else []
    try:
        manifest, previous_files = __read_manifest()
        current_files = __read_source(link)
        current_hashes = __set_hashes(current_files)
        settings_changed = __settings_changed(manifest, chunk_size, overlap)
        changed_paths = __get_paths_to_change(
            current_hashes, previous_files, settings_changed
        )
        unchanged_paths = set(current_hashes) - changed_paths
        chunks = __get_unchanged_chunks(previous_chunks, unchanged_paths)
        files_to_chunk = sorted(Path(path) for path in changed_paths)
        return __chunk_changed_files(chunks, files_to_chunk, chunk_size, overlap)
    except json.decoder.JSONDecodeError as error:
        raise RuntimeError ("Error while reading JSON.") from error


def __set_tokens(tokens: List[Token], chunks: List[Chunk]) -> None:
    """Sets tokens for chunks."""
    for chunk in tqdm(
        chunks,
        desc="Adding token data",
        unit=" chunk",
    ):
        chunk.set_tokens(tokens)


def __delete_all() -> None:
    processed_dir = Path("data/processed")
    if processed_dir.is_symlink():
        processed_dir.unlink()
    elif processed_dir.is_dir():
        shutil.rmtree(processed_dir)
    elif processed_dir.exists():
        processed_dir.unlink()


def index(max_chunk_size: int = 2000, link: str | None = None) -> None:
    """Making chunks, tokens and saving files hash."""
    if link:
        __delete_all()
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = min(int(max_chunk_size), 2000)
    if int(max_chunk_size) > 2000:
        print("Max chunk size lowered to 2000")
    overlap = max(int(chunk_size / 4), 1)
    print(link)
    #try:
    chunks = __get_all_chunks(min(chunk_size, 2000), overlap, link)
    tokens = Tokenizer.count_each_token(chunks)
    __set_tokens(tokens, [chunk for chunk in chunks if chunk.changed])
    save_tokens_to_json(tokens, str(processed_dir / "tokens.json"))
    save_chunks_by_file(chunks, str(processed_dir / "chunks"))
    save_index_manifest(chunk_size, overlap, link, processed_dir)
    #except Exception as e:
        #reindex(chunk_size, e)


def reindex(max_chunk_size: int, e: Exception) -> None:
    """Delete the processed index and rebuild it from data/raw."""
    __delete_all()
    print(e, 'Removed "data/processed". Rebuilding the index...')
    index(max_chunk_size)