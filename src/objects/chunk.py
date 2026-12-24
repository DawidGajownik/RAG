"""Text chunks and their source metadata."""

from pathlib import Path
from typing import Optional, List
from .token import Token
from ..models import MinimalSource


class Chunk:
    """Represent a text fragment with metadata and tokens."""

    def __init__(
        self,
        path: Path,
        start: int,
        path_output: Path = Path(),
        tokens: dict[str, int] | None = None,
        content: str = "",
    ) -> None:
        """Initialize the chunk."""
        self.path = path
        self.path_output = path_output
        self.start = start
        self.content = content
        self.end = start + len(content)
        self.tokens = tokens if tokens is not None else {}
        self._divider_index: Optional[int] = None
        self.changed = False
        self.bm25_score = 0.0
        self.vec_score = 0.0

    def to_minimal_source(self) -> MinimalSource:
        """Convert the chunk to a minimal source."""
        return MinimalSource(
            file_path=self.path.as_posix(),
            first_character_index=self.start,
            last_character_index=self.end,
        )

    @property
    def length(self) -> int:
        """Return the content length."""
        return len(self.content)

    @property
    def is_empty(self) -> bool:
        """Check whether the chunk is empty."""
        return self.length == 0

    def set_tokens(self, tokens: List[Token]) -> None:
        """Count and store matching tokens."""
        from ..tools.tokenizer import Tokenizer
        chunk_tokens = Tokenizer.count_tokens_for_chunk(self.content, tokens)
        self.tokens = {
            token.content: token.count
            for token in chunk_tokens
        }

    def append(self, text: str) -> None:
        """Append text and update the end position."""
        self.content += text
        self.end += len(text)

    def can_fit(self, text: str, max_size: int) -> bool:
        """Check whether text fits within the size limit."""
        return self.length + len(text) < max_size

    def mark_divider(self) -> None:
        """Mark the current position as a split point."""
        self._divider_index = self.length

    def has_divider(self) -> bool:
        """Check whether a split point exists."""
        return self._divider_index is not None

    def split_at_divider(self) -> str:
        """Split at the marked position and return the remainder."""
        if self._divider_index is None:
            return ""
        rest = self.content[self._divider_index:]
        self.content = self.content[:self._divider_index]
        self.end = self.start + len(self.content)
        self._divider_index = None
        return rest

    def get_overlap(self, overlap: int) -> str:
        """Return the trailing text of the requested length."""
        if overlap <= 0:
            return ""
        return self.content[-overlap:]

    def __str__(self) -> str:
        """Return a string representation of the chunk."""
        return (
            f"Chunk(path={self.path}, "
            f"content={self.content}, start={self.start}, end={self.end})"
        )
