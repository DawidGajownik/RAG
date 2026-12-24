"""Public API for the RAG pipeline."""

from .evaluate import evaluate, evaluate_with_moulinette
from .retrieve import answer, answer_dataset, search, search_dataset
from .index import index, reindex

__all__ = [
    "index",
    "reindex",
    "answer",
    "answer_dataset",
    "evaluate",
    "evaluate_with_moulinette",
    "search",
    "search_dataset",
]
