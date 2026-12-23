import json
from pathlib import Path
from typing import Optional, List

from .json_utils import load_records_from_json
from .token import Token
from .tokenizer import Tokenizer
from ..models import MinimalSource


class Chunk:
    def __init__(
        self,
        path: Path,
        start: int,
        path_output: Path = Path(),
        tokens: dict[str, int] | None = None,
        content: str = "",
    ) -> None:
        self.path = path
        self.path_output = path_output
        self.start = start
        self.content = content
        self.end = start + len(content)
        self.tokens = tokens if tokens is not None else {}
        self._divider_index: Optional[int] = None
        self.changed = False

    def to_minimal_source(self) -> MinimalSource:
        return MinimalSource(
            file_path=self.path.as_posix(),
            first_character_index=self.start,
            last_character_index=self.end,
        )

    @classmethod
    def source_path(cls) -> Path:
        """Reads manifest file (json file with listed all chunked previously files with hashes"""
        manifest_path = Path("data/processed/index_manifest.json")
        if manifest_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
            condition = bool(manifest.get("github"))
            if condition:
                return Path("data/downloaded")
        return Path("data/raw")



    @classmethod
    def from_json(cls, json_path: str | Path = "data/processed/chunks") -> list["Chunk"]:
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
                    raise ValueError(f"Invalid start at record {index} in {file}")

                if not isinstance(end, int) or isinstance(end, bool) or end < start:
                    raise ValueError(f"Invalid range at record {index} in {file}")

                if not isinstance(tokens, dict):
                    raise ValueError(f"Invalid tokens at record {index} in {file}")

                if any(
                        not isinstance(word, str)
                        or not isinstance(count, int)
                        or isinstance(count, bool)
                        for word, count in tokens.items()
                ):
                    raise ValueError(f"Invalid token in record {index} in {file}")

                relative_path = (
                    file.relative_to(chunks_dir)
                    if chunks_dir.is_dir()
                    else Path(file.name)
                )
                chunk = cls(
                    path=cls.source_path() / relative_path,
                    path_output=Path("data/processed") / relative_path,
                    start=start,
                    content="",
                    tokens=tokens,
                )
                chunk.end = end
                chunks.append(chunk)

        return chunks

    @property
    def length(self) -> int:
        return len(self.content)

    @property
    def is_empty(self) -> bool:
        return self.length == 0

    def set_tokens(self, tokens: List[Token]) -> None:
        chunk_tokens = Tokenizer.count_tokens_for_chunk(self.content, tokens)
        self.tokens = {
            token.content: token.count
            for token in chunk_tokens
        }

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

    def __str__(self) -> str:
        return (
            f"Chunk(path={self.path}, "
            f"content={self.content}, start={self.start}, end={self.end})"
        )
