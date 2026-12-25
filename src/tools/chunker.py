"""Split source files into chunks and maintain the persisted index."""

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from typing import List, Tuple, Dict

from tqdm import tqdm
from ..objects import Chunk, Token
from ..utils import load_records_from_json


def _source_path() -> Path:
    """
    Reads manifest file
    (json file with listed all chunked previously files with hashes
    """
    manifest_path = Path("data/processed/index_manifest.json")
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        condition = bool(manifest.get("github"))
        if condition:
            return Path("data/downloaded")
    return Path("data/raw")


def _file_hash(path: Path) -> str:
    """File hash :)"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_manifest(manifest: dict) -> None:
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


def _read_manifest() -> Tuple[Dict, Dict]:
    """
    Reads manifest file
    (json file with listed all chunked previously files with hashes
    """
    manifest_path = Path("data/processed/index_manifest.json")
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        _validate_manifest(manifest)
        previous_files = manifest.get("files", {})
    else:
        manifest = {}
        previous_files = {}
    return manifest, previous_files


def _download_repository(link: str) -> Path | None:
    """Download and extract a repository archive."""
    import requests
    try:
        zip_url = link.rstrip("/").removesuffix(".git") + "/archive/HEAD.zip"
        response = requests.get(zip_url, timeout=60)
        response.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            zf.extractall("data/downloaded")
        return Path("data/downloaded")
    except Exception:
        print("Houston we have a problem with downloading repository")
        return None


def _read_source(link: str | None) -> List[Path]:
    """Reads folder with source files and returns list of paths."""
    source_dir = Path("data/raw") if not link else _download_repository(link)
    if not source_dir:
        return []
    return sorted(
            path for path in source_dir.rglob("*") if path.is_file()
        )


def _set_hashes(
        current_files: List[Path]
) -> Dict:
    """Returns hashes for all source files."""
    return {path.as_posix(): _file_hash(path) for path in current_files}


def _settings_changed(
    manifest: Dict,
    chunk_size: int,
    overlap: int,
) -> bool:
    """Checks if the chunking settings were changed."""
    return (
            manifest.get("chunk_size") != chunk_size
            or manifest.get("overlap") != overlap)


def _get_paths_to_change(
        current_hashes: dict[str, str],
        previous_files: dict[str, str],
        settings_changed: bool,
) -> set[str]:
    """
    If chunking settings weren't changed,
    returns list of changed files,
    if they were, returns list of all files
    """
    return {
            path
            for path, path_hash in current_hashes.items()
            if settings_changed or previous_files.get(path) != path_hash
        }


def _set_content_to_chunks_objects(
        chunks: List[Chunk]
) -> List[Chunk]:
    """
    Reading content for all unchanged chunks,
    and setting it to chunk objects.
    """
    file_contents: dict[str, str] = {}
    for chunk in chunks:
        source_path = chunk.path.as_posix()
        if source_path not in file_contents:
            with Path(source_path).open(
                    "r", encoding="utf-8", newline=""
            ) as file:
                file_contents[source_path] = file.read()
        chunk.content = file_contents[source_path][chunk.start:chunk.end]
    return chunks


def _get_unchanged_chunks(
    previous_chunks: List[Chunk],
    unchanged_paths: set[str],
) -> List[Chunk]:
    """Returns list of chunks of unchanged files."""
    chunks = [
            chunk
            for chunk in previous_chunks
            if chunk.path.as_posix() in unchanged_paths
        ]
    return _set_content_to_chunks_objects(chunks)


def _path_to_lines(path: Path) -> List[str]:
    """Read a UTF-8 text file while preserving its line endings."""
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            content = f.read()
            return content.splitlines(keepends=True) if content else []
    except UnicodeDecodeError:
        return []
    except OSError as error:
        raise RuntimeError(f"Cannot read {path}") from error


def _chunk_file(
        path: Path,
        chunk_size: int,
        overlap: int
) -> List[Chunk]:
    """Split a source file into bounded chunks with optional overlap."""
    lines = _path_to_lines(path)
    chunks = []
    current = Chunk(path, start=0)

    for line in lines:
        if len(line) <= chunk_size:
            while not current.can_fit(
                    line, chunk_size
            ) and not current.is_empty:
                if current.has_divider():
                    rest = current.split_at_divider()
                    next_start = current.end
                    next_content = rest
                else:
                    cur_overlap = overlap if (
                            overlap + len(line) < chunk_size
                    ) else 0
                    next_start = max(0, current.end - cur_overlap)
                    next_content = current.get_overlap(cur_overlap)

                chunks.append(current)
                current = Chunk(
                    path,
                    start=next_start,
                    content=next_content,
                )

            stripped = line.lstrip()
            if current.path.suffix == '.py' and (
                    stripped.startswith("class ") or (
                    stripped.startswith("def ") and not current.is_empty)
            ):
                current.mark_divider()

            current.append(line)

        else:
            if not current.is_empty:
                chunks.append(current)
                pos_start = current.end
            else:
                pos_start = current.start

            step = max(1, chunk_size - overlap)
            last_end = pos_start
            for pos in range(0, len(line), step):
                piece = line[pos:pos + chunk_size]
                long_chunk = Chunk(path, start=pos_start + pos, content=piece)
                chunks.append(long_chunk)
                last_end = long_chunk.end
                if pos + chunk_size >= len(line):
                    break

            current = Chunk(path, start=last_end)

    if not current.is_empty and current.length <= chunk_size:
        chunks.append(current)
    return chunks


def _chunk_changed_files(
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
        chunks_added = _chunk_file(path, chunk_size, overlap)
        for chunk in chunks_added:
            chunk.changed = True
        chunks.extend(chunks_added)
    return chunks


class Chunker:
    """Create, load, and maintain persisted source chunks."""

    @classmethod
    def get_all_chunks(
            cls,
            chunk_size: int,
            overlap: int,
            link: str | None
    ) -> List[Chunk]:
        """Cutting files content and converting them to Chunk objects."""
        chunks_dir = Path("data/processed/chunks")
        previous_chunks = cls.from_json() if chunks_dir.is_dir() else []
        try:
            manifest, previous_files = _read_manifest()
            current_files = _read_source(link)
            current_hashes = _set_hashes(current_files)
            settings_changed = _settings_changed(manifest, chunk_size, overlap)
            changed_paths = _get_paths_to_change(
                current_hashes, previous_files, settings_changed
            )
            unchanged_paths = set(current_hashes) - changed_paths
            chunks = _get_unchanged_chunks(previous_chunks, unchanged_paths)
            files_to_chunk = sorted(Path(path) for path in changed_paths)
            return _chunk_changed_files(
                chunks, files_to_chunk, chunk_size, overlap
            )
        except json.decoder.JSONDecodeError as error:
            raise RuntimeError("Error while reading JSON.") from error

    @classmethod
    def set_tokens(
            cls,
            tokens: List[Token],
            chunks: List[Chunk]
    ) -> None:
        """Sets tokens for chunks."""
        for chunk in tqdm(
            chunks,
            desc="Adding token data",
            unit=" chunk",
        ):
            chunk.set_tokens(tokens)

    @classmethod
    def delete_all(cls) -> None:
        """Remove the processed index directory and its contents."""
        processed_dir = Path("data/processed")
        if processed_dir.is_symlink():
            processed_dir.unlink()
        elif processed_dir.is_dir():
            shutil.rmtree(processed_dir)
        elif processed_dir.exists():
            processed_dir.unlink()

    @classmethod
    def from_json(
            cls,
            json_path: str | Path = "data/processed/chunks"
    ) -> list["Chunk"]:
        """Load and validate chunks from JSON files."""
        chunks_dir = Path(json_path)
        files = (
            [p for p in chunks_dir.rglob("*") if p.is_file()]
            if chunks_dir.is_dir()
            else [chunks_dir]
        )

        chunks: list[Chunk] = []

        for file in files:
            for index, record in enumerate(load_records_from_json(file)):
                start = record.get("start")
                end = record.get("end")
                tokens = record.get("tokens", {})

                if not isinstance(start, int) or isinstance(start, bool):
                    raise ValueError(
                        f"Invalid start at record {index} in {file}"
                    )

                if (not isinstance(end, int) or
                        isinstance(end, bool) or end < start):
                    raise ValueError(
                        f"Invalid range at record {index} in {file}"
                    )

                if not isinstance(tokens, dict):
                    raise ValueError(
                        f"Invalid tokens at record {index} in {file}"
                    )

                if any(
                        not isinstance(word, str)
                        or not isinstance(count, int)
                        or isinstance(count, bool)
                        for word, count in tokens.items()
                ):
                    raise ValueError(
                        f"Invalid token in record {index} in {file}"
                    )

                relative_path = (
                    file.relative_to(chunks_dir)
                    if chunks_dir.is_dir()
                    else Path(file.name)
                )
                chunk = Chunk(
                    path=_source_path() / relative_path,
                    path_output=Path("data/processed") / relative_path,
                    start=start,
                    content="",
                    tokens=tokens,
                )
                chunk.end = end
                chunks.append(chunk)

        return chunks
