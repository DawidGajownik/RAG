"""Read and write JSON data used by the index and application."""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, List

from accelerate.utils import tqdm
from pydantic import BaseModel

if TYPE_CHECKING:
    from objects.chunk import Chunk
    from objects.token import Token


def write_json(content: BaseModel, output_path: str | Path) -> None:
    """Write a Pydantic model to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(content.model_dump(), indent=2), encoding="utf-8")


def __chunk_to_dict(chunk: "Chunk") -> dict[str, object]:
    """
    Serialize chunk metadata without
    embedding source text or transient state.
    """
    return {
        "start": chunk.start,
        "end": chunk.end,
        "tokens": chunk.tokens,
    }


def __token_to_dict(tokens: List["Token"]) -> dict[str, float]:
    """Serialize corpus tokens as token text to IDF mappings."""
    return {token.content: token.idf for token in tokens}


def __relative_source_path(source_path: Path) -> Path:
    """Return a path relative to the raw or downloaded source directory."""
    try:
        return source_path.relative_to("data/raw")
    except ValueError:
        try:
            return source_path.relative_to("data/downloaded")
        except ValueError:
            return Path(source_path.name)


def save_chunks_by_file(chunks: List["Chunk"], output_directory: str) -> None:
    """Save changed chunks by source file and remove stale outputs."""
    grouped_chunks: dict[Path, list["Chunk"]] = {}
    for chunk in chunks:
        grouped_chunks.setdefault(chunk.path, []).append(chunk)

    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_outputs = {
        __relative_source_path(source_path) for source_path in grouped_chunks
    }
    files_to_save = [
        (source_path, source_chunks)
        for source_path, source_chunks in grouped_chunks.items()
        if any(chunk.changed for chunk in source_chunks)
    ]

    for source_path, source_chunks in tqdm(
        files_to_save,
        total=len(files_to_save),
        desc="Saving files",
        unit=" files",
    ):
        relative_path = __relative_source_path(source_path)
        output_path = output_dir / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        records = [__chunk_to_dict(chunk) for chunk in source_chunks]
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(records, file, ensure_ascii=False, indent=4)

    files_to_delete = [
        output_path
        for output_path in output_dir.rglob("*")
        if output_path.is_file()
        and output_path.relative_to(output_dir) not in expected_outputs
    ]
    for output_path in tqdm(
        files_to_delete,
        total=len(files_to_delete),
        desc="Deleting stale files",
        unit=" files",
    ):
        output_path.unlink()


def save_tokens_to_json(tokens: List["Token"], output_file: str) -> None:
    """Save token IDF values as a JSON object."""
    records = __token_to_dict(tokens)
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=4)


def load_records_from_json(input_file: str | Path) -> List[dict[str, object]]:
    """Load a JSON array containing objects."""
    try:
        with Path(input_file).open("r", encoding="utf-8") as file:
            data: object = json.load(file)

        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {input_file}")

        records: List[dict[str, object]] = []
        for index, item in enumerate(data):
            if not isinstance(item, dict) or not all(
                isinstance(key, str) for key in item
            ):
                raise ValueError(
                    f"Expected a JSON object at index {index} in {input_file}"
                )
            records.append(dict(item))

        return records
    except Exception:
        return []


def save_index_manifest(
    chunk_size: int,
    overlap: int,
    link: str | None,
    directory: Path,
) -> None:
    """Save index settings and hashes for the current source files."""
    raw_dir = Path("data/raw" if not link else "data/downloaded")
    files = {
        file.as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(raw_dir.rglob("*"))
        if file.is_file()
    }
    index_manifest = {
        "github": link is not None,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "files": files,
    }
    with (
            directory / "index_manifest.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(index_manifest, file, ensure_ascii=False, indent=4)
