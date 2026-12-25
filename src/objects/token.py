"""Token frequency and inverse-document-frequency model."""

import math


class Token:
    """Represent a token with its frequency and IDF score."""

    def __init__(
        self,
        content: str,
        count: int,
        total_chunks: int = 0,
        idf: float | None = None,
    ) -> None:
        """Initialize the token and its IDF score."""
        self.content = content
        self.count = count
        self.idf: float = (
            idf if idf is not None else self._compute_idf(count, total_chunks)
        )

    @staticmethod
    def _compute_idf(doc_freq: int, total_chunks: int) -> float:
        """Calculate the inverse document frequency."""
        if total_chunks <= 0 or doc_freq <= 0:
            return 0.0
        return math.log(
            (total_chunks - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)

    def __repr__(self) -> str:
        """Return a developer-friendly token representation."""
        return (
            f"Token(content={self.content!r}, count={self.count}, "
            f"idf={self.idf:.4f})"
        )
