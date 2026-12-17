from pathlib import Path
from typing import Optional, Union, List

from Index.json_utils import JsonUtils
from Index.token import Token
from Index.tokenizer import Tokenizer
from models.minimal_source import MinimalSource


class Chunk:
    def __init__(
        self,
        path: Path,
        start: int,
        tokens: List[Token] = [],
        content: str = "",
        python_chunk: bool = False
    ) -> None:
        self.path = path
        self.filetype = path.suffix
        self.start = start
        self.content = content
        self.end = start + len(content)
        self.chunk_class: Union[str, None] = None
        self.tokens: list = tokens
        self.tokens_json = {}
        self.python_chunk = python_chunk
        self._divider_index: Optional[int] = None

    def to_json(self) -> dict[str, object]:
        """Return this chunk as a JSON-serializable record."""
        return JsonUtils.chunk_to_dict(self)

    def to_minimal_source(self) -> MinimalSource:
        return MinimalSource(
            file_path=self.path.as_posix(),
            first_character_index=self.start,
            last_character_index=self.end,
        )

    @classmethod
    def from_json(
        cls, json_path: str | Path = "data/processed/chunks"
    ) -> List["Chunk"]:
        """Load chunk objects from the processed index JSON file."""
        chunks_dir = Path(json_path)

        if chunks_dir.is_dir():
            files = [p for p in chunks_dir.rglob("*") if p.is_file()]
        else:
            files = [chunks_dir]

        records: list[tuple[Path, dict[str, object]]] = []
        for file in files:
            records.extend(
                (file, record)
                    for record in JsonUtils.load_records_from_json(file)
            )
        chunks: List[Chunk] = []
        for index, (chunk_file, record) in enumerate(records):
            path = Path("data/raw") / chunk_file.relative_to(chunks_dir)
            start = record.get("start")
            content = record.get("content", "")
            python_chunk = record.get("python_chunk", False)
            tokens = record.get("tokens", [])
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(content, str)
                or not isinstance(python_chunk, bool)
                or not isinstance(tokens, (list, dict))
            ):
                raise ValueError(
                    f"Invalid chunk record at index {index} in {json_path}"
                )

            end = record.get("end", start + len(content))
            if (
                not isinstance(end, int)
                or isinstance(end, bool)
                or end < start
                or (
                    "content" in record
                    and end != start + len(content)
                )
            ):
                raise ValueError(
                    f"Invalid chunk range at index {index} in {json_path}"
                )

            chunk = cls(
                path=Path(path),
                start=start,
                content=content,
                python_chunk=python_chunk,
            )
            chunk.end = end
            if isinstance(tokens, dict):
                chunk.tokens = []
                for content, token_data in tokens.items():
                    if (
                        not isinstance(content, str)
                        or not isinstance(token_data, dict)
                        or not isinstance(token_data.get("count"), int)
                        or isinstance(token_data.get("count"), bool)
                        or not isinstance(token_data.get("idf"), (int, float))
                        or isinstance(token_data.get("idf"), bool)
                    ):
                        raise ValueError(
                            f"Invalid chunk tokens at index {index} in {json_path}"
                        )
                    chunk.tokens.append(
                        {
                            "content": content,
                            "count": token_data["count"],
                            "idf": float(token_data["idf"]),
                        }
                    )
            else:
                chunk.tokens = tokens

            content_checked = record.get("content_checked", "")
            if isinstance(content_checked, str):
                chunk.content_checked = content_checked

            chunk_class = record.get("chunk_class")
            if isinstance(chunk_class, str) or chunk_class is None:
                chunk.chunk_class = chunk_class

            tokens_json = record.get("tokens_json", {})
            if isinstance(tokens_json, dict):
                chunk.tokens_json = tokens_json

            divider_index = record.get("_divider_index")
            if isinstance(divider_index, int) or divider_index is None:
                chunk._divider_index = divider_index

            chunks.append(chunk)

        return chunks

    @property
    def length(self) -> int:
        return len(self.content)

    @property
    def is_empty(self) -> bool:
        return self.length == 0

    def set_tokens(self, tokens: List[Token]):

        self.tokens = Tokenizer.count_tokens_for_chunk(self.content, tokens)
        self.tokens = JsonUtils.object_to_dict(self.tokens)

    def append(self, text: str) -> None:
        """Dopisuje tekst i automatycznie przesuwa pozycję end."""
        self.content += text
        self.end += len(text)

    def can_fit(self, text: str, max_size: int) -> bool:
        return self.length + len(text) < max_size

    def mark_divider(self) -> None:
        """Zapisuje aktualny koniec treści jako punkt podziału (np. przed class/def)."""
        self._divider_index = self.length

    def has_divider(self) -> bool:
        return self._divider_index is not None

    def split_at_divider(self) -> str:
        """Odcina fragment od zapamiętanego podziału i zwraca go jako resztę."""
        if self._divider_index is None:
            return ""
        rest = self.content[self._divider_index:]
        self.content = self.content[:self._divider_index]
        self.end = self.start + len(self.content)
        self._divider_index = None
        return rest

    def get_overlap(self, overlap: int) -> str:
        """Zwraca końcówkę chunka o zadanej długości zakładki."""
        if overlap <= 0:
            return ""
        return self.content[-overlap:]

    def set_class(self, chunk_class: Union[str, None]) -> None:
        self.chunk_class = chunk_class

    def set_content_checked(self, content_checked: str) -> None:
        self.content_checked = content_checked

    def __str__(self) -> str:
        return (
            f"Chunk(path={self.path}, chunk_class={self.chunk_class}, "
            f"content={self.content}, start={self.start}, end={self.end})"
        )
