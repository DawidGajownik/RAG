import json
from pathlib import Path
from typing import TYPE_CHECKING, List, Any

from accelerate.utils import tqdm
from yaml import tokens

if TYPE_CHECKING:
    from Index.chunk import Chunk
    from Index.token import Token


class JsonUtils:
    @classmethod
    def object_to_dict(cls, objects: List) -> dict[Any, Any]:
        return {o.content: o.count for o in objects}

    @classmethod
    def chunk_to_dict(cls, chunk: "Chunk") -> dict[str, object]:
        """Serialize chunk metadata without embedding its source text."""
        record = vars(chunk).copy()
        record.pop("path", None)
        record.pop("filetype", None)
        record.pop("content", None)
        record.pop("content_checked", None)
        record.pop("tokens_json", None)
        record.pop("python_chunk", None)
        record.pop("_divider_index", None)
        record.pop("chunk_class", None)
        record["tokens"] = chunk.tokens
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in record.items()
        }

    @classmethod
    def token_to_dict(cls, tokens: List["Token"]) -> dict[str, float]:
        """Serialize corpus tokens as token text to IDF mappings."""
        return {token.content: token.idf for token in tokens}

    @classmethod
    def save_chunks_by_file(cls, chunks: List["Chunk"], output_directory: str) -> None:
        grouped_chunks: dict[Path, list["Chunk"]] = {}
        for chunk in chunks:
            grouped_chunks.setdefault(chunk.path, []).append(chunk)
        output_dir = Path(output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)

        def relative_source_path(source_path: Path) -> Path:
            try:
                return source_path.relative_to("data/raw")
            except ValueError:
                return Path(source_path.name)

        expected_outputs = {
            relative_source_path(source_path) for source_path in grouped_chunks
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
            relative_path = relative_source_path(source_path)
            output_path = output_dir / relative_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            records = [cls.chunk_to_dict(chunk) for chunk in source_chunks]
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


    @classmethod
    def save_chunks_to_json(
        cls, chunks: List["Chunk"], output_file: str
    ) -> None:
        records = [cls.chunk_to_dict(chunk) for chunk in chunks]
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=4)

    @classmethod
    def save_tokens_to_json(
        cls, tokens: List["Token"], output_file: str
    ) -> None:
        records = cls.token_to_dict(tokens)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=4)

    @classmethod
    def load_records_from_json(
        cls, input_file: str | Path
    ) -> List[dict[str, object]]:
        """Load a JSON array containing objects."""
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
            records.append({key: value for key, value in item.items()})

        return records
