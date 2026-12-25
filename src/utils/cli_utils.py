"""Helpers for validating command-line arguments."""

from enum import Enum


class Command(Enum):
    """Define commands and their required arguments."""

    SEARCH = (
        "search",
        ("query", "k"),
        "search --query QUERY --k K",
    )

    EVALUATE = (
        "evaluate",
        ("student_search_results_path", "dataset_path"),
        "evaluate STUDENT_SEARCH_RESULTS_PATH DATASET_PATH",
    )

    ANSWER = (
        "answer",
        ("query",),
        "answer --query QUERY",
    )

    SEARCH_DATASET = (
        "search_dataset",
        ("dataset", "k"),
        "search_dataset --dataset DATASET --k K",
    )

    ANSWER_DATASET = (
        "answer_dataset",
        ("student_search_results_path",),
        "answer_dataset --student_search_results_path DATASET",
    )

    def __init__(
        self,
        command: str,
        required: tuple[str, ...],
        usage: str,
    ) -> None:
        """Init"""
        self.command = command
        self.required = required
        self.usage = usage


def wrong_args(
    command: Command,
    *args: object,
) -> bool:
    """Check whether all required arguments are provided."""
    if len(args) != len(command.required):
        raise ValueError("Invalid number of arguments.")

    missing = [
        name
        for name, value in zip(command.required, args)
        if value is None
        or (isinstance(value, str) and not value.strip())
    ]

    if not missing:
        return False

    print(
        f"Missing required argument(s) for '{command.command}': "
        f"{', '.join(missing)}.\n"
        f"Usage: {command.usage}"
    )
    return True


def check_k(k: int | str) -> None:
    try:
        int(k)
    except ValueError:
        raise ValueError("Bro, k must be integer.")
    if int(k) < 1 or int(k) > 50:
        raise ValueError("Bro, k must be between 0 and 50.")
