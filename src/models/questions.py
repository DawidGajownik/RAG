"""Question and dataset models."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from .minimal_source import MinimalSource


class UnansweredQuestion(BaseModel):
    """Question without an answer."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Question with an answer and supporting sources."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Collection of answered and unanswered questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]

    @classmethod
    def read(cls, dataset_path: str) -> RagDataset:
        try:
            return cls.model_validate_json(
                Path(dataset_path).read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            raise FileNotFoundError(f"File '{dataset_path}' not found.")
        except TypeError:
            raise TypeError("Probably empty path.")
