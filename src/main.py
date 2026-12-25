"""Core application entry point."""
import fire

from .pipeline import (
    index,
    reindex,
    answer,
    answer_dataset,
    evaluate,
    search,
    search_dataset,
)
from .pipeline.test import test
from .extras import run_show, API


def chat() -> None:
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
    )


def main() -> None:
    """Run the application."""
    # fire.Fire({
    #     "test": test,
    #     "index": index,
    #     "reindex": reindex,
    #     "search": search,
    #     "answer": answer,
    #     "search_dataset": search_dataset,
    #     "answer_dataset": answer_dataset,
    #     "evaluate": evaluate,
    #     "show": show,
    #     "chat": chat
    # })
    try:
        fire.Fire({
            "test": test,
            "index": index,
            "reindex": reindex,
            "search": search,
            "answer": answer,
            "search_dataset": search_dataset,
            "answer_dataset": answer_dataset,
            "evaluate": evaluate,
            "show": show,
            "chat": chat
        })
    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(e, "Reindex once again.")
