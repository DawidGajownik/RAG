"""Models for search results and generated answers."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from .minimal_source import MinimalSource


class MinimalSearchResults(BaseModel):
    """Retrieved sources for a single question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results with a generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Dataset search results with the top-k parameter."""

    search_results: list[MinimalSearchResults]
    k: int

    @classmethod
    def read(
            cls,
            student_search_results_path: str | None
    ) -> StudentSearchResults:
        if not isinstance(student_search_results_path, str):
            raise ValueError("Path can't be empty.")
        try:
            return StudentSearchResults.model_validate_json(
                Path(student_search_results_path).read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            raise FileNotFoundError(
                f"File '{student_search_results_path}"
                f"' not found.")


class StudentSearchResultsAndAnswer(BaseModel):
    """Dataset search results with generated answers."""

    search_results: list[MinimalAnswer]
    k: int
