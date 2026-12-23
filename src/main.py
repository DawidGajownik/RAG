"""Core application entry point."""
import fire

from .objects import index, reindex
from .pipeline import (
    answer,
    answer_dataset,
    evaluate,
    evaluate_with_moulinette,
    search,
    search_dataset,
)
from .extras import run_show, API

def rag_api() -> None:
    """Runs api"""
    api = API()
    api.run()


def show() -> None:
    """Run the interactive guided pipeline."""
    run_show(
        index,
        search,
        answer,
        search_dataset,
        answer_dataset,
        evaluate,
        evaluate_with_moulinette,
    )


def main() -> None:
    """Run the application."""
    fire.Fire({
        "index": index,
        "reindex": reindex,
        "search": search,
        "answer": answer,
        "search_dataset": search_dataset,
        "answer_dataset": answer_dataset,
        "evaluate": evaluate,
        "show": show,
        "api": rag_api
    })
    try:
        fire.Fire({
            "index": index,
            "reindex": reindex,
            "search": search,
            "answer": answer,
            "search_dataset": search_dataset,
            "answer_dataset": answer_dataset,
            "evaluate": evaluate,
            "show": show,
            "api": rag_api
        })
    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(e, "Reindex once again.")
