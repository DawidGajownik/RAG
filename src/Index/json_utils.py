import json
from pathlib import Path
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from Index.chunk import Chunk
    from Index.token import Token


class JsonUtils:
    @classmethod
    def object_to_dict(cls, objects: List) -> List[dict]:
        json_chunks = [
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(obj).items()}
            for obj in objects if obj
        ]
        return json_chunks

    @classmethod
    def chunk_to_dict(cls, chunk: "Chunk") -> dict[str, object]:
        """Serialize chunk metadata without embedding its source text."""
        record = vars(chunk).copy()
        record.pop("content", None)
        record.pop("content_checked", None)
        record.pop("tokens_json", None)
        record.pop("python_chunk", None)
        record.pop("_divider_index", None)
        record.pop("chunk_class", None)
        record["tokens"] = {
            token["content"]: {
                "count": token["count"],
                "idf": token["idf"],
            }
            for token in chunk.tokens
        }
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in record.items()
        }

    @classmethod
    def token_to_dict(cls, tokens: List["Token"]) -> dict[str, float]:
        """Serialize corpus tokens as token text to IDF mappings."""
        return {token.content: token.idf for token in tokens}

    @classmethod
    def save_dict_to_json(cls, chunks: List, output_file: str) -> None:
        json_chunks = cls.object_to_dict(chunks)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(json_chunks, f, ensure_ascii=False, indent=4)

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
