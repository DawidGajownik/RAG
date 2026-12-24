"""Models for search results and generated answers."""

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


class StudentSearchResultsAndAnswer(BaseModel):
    """Dataset search results with generated answers."""

    search_results: list[MinimalAnswer]
    k: int
