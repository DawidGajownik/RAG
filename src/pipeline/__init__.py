"""Public API for the RAG pipeline."""

from .evaluate import evaluate, evaluate_with_moulinette
from .pipeline import answer, answer_dataset, search, search_dataset, load_model

__all__ = [
    "answer",
    "answer_dataset",
    "evaluate",
    "evaluate_with_moulinette",
    "search",
    "search_dataset",
    "load_model"
]