import math
import json
from pathlib import Path
from typing import List, Dict

from Index.json_utils import JsonUtils


class Token:
    def __init__(
        self,
        content: str,
        count: int,
        total_chunks: int = 0,
        idf: float | None = None,
    ) -> None:
        self.content = content
        self.count = count
        self.idf: float = (
            idf if idf is not None else self._compute_idf(count, total_chunks)
        )

    @classmethod
    def json_to_dict(
        cls, json_path: str | Path = "data/processed/tokens.json"
    ) -> Dict:
        with Path(json_path).open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data


    @classmethod
    def from_json(
        cls, json_path: str | Path = "data/processed/tokens.json"
    ) -> List["Token"]:
        """Load token objects from the processed index JSON file."""
        with Path(json_path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            tokens: List[Token] = []
            for content, idf in data.items():
                if not isinstance(content, str) or not isinstance(
                    idf, (int, float)
                ) or isinstance(idf, bool):
                    raise ValueError(f"Invalid token record in {json_path}")
                tokens.append(cls(content, 0, idf=float(idf)))
            return tokens

        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON object in {json_path}")

        tokens: List[Token] = []
        for index, record in enumerate(JsonUtils.load_records_from_json(json_path)):
            content = record.get("content")
            count = record.get("count")
            idf = record.get("idf")
            if (
                not isinstance(content, str)
                or not isinstance(count, int)
                or isinstance(count, bool)
                or not isinstance(idf, (int, float))
                or isinstance(idf, bool)
            ):
                raise ValueError(
                    f"Invalid token record at index {index} in {json_path}"
                )
            tokens.append(cls(content, count, idf=float(idf)))

        return tokens

    @staticmethod
    def _compute_idf(doc_freq: int, total_chunks: int) -> float:
        if total_chunks <= 0 or doc_freq <= 0:
            return 0.0
        return math.log((total_chunks - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)

    def __repr__(self) -> str:
        return (
            f"Token(content={self.content!r}, count={self.count}, "
            f"idf={self.idf:.4f})"
        )
