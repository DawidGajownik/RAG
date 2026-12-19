"""Interactive guided pipeline UI."""
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from .models import StudentSearchResults
from .show_messages import (
    ANSWER_PATH_DEFAULT,
    ANSWER_DIRECTORY_PROMPT,
    ANSWERED_DATASET_FILE_PROMPT,
    CONTINUE_PROMPT,
    DATASET_ANSWER_DIRECTORY,
    DATASET_ANSWER_START,
    DATASET_COMPLETE,
    DATASET_EVALUATION_START,
    DATASET_FILE_PROMPT,
    DATASET_SEARCH_DIRECTORY,
    DATASET_SEARCH_START,
    DATASET_WORKFLOWS,
    INDEXING_INTRO,
    INDEXING_OUTPUT_INFO,
    K_PROMPT,
    OUTPUT_PATH_PROMPT,
    QUESTION_DEFAULT,
    QUESTION_PROMPT,
    SEARCH_DIRECTORY_PROMPT,
    SEARCH_OUTPUT_INFO,
    SEARCH_PATH_DEFAULT,
)


def run_show(
    index: Callable[..., Any],
    search: Callable[..., Any],
    answer: Callable[..., Any],
    search_dataset: Callable[..., Any],
    answer_dataset: Callable[..., Any],
    evaluate: Callable[..., Any],
    evaluate_with_moulinette: Callable[..., Any],
) -> None:
    console = Console()

    def ask(prompt: str, default: str = "") -> str:
        response = Prompt.ask(
            f"[bold cyan]{prompt}[/]",
            default=default,
            console=console,
        )
        return response or ""

    def pause() -> None:
        console.input(f"[dim]{CONTINUE_PROMPT}[/]")

    def show_stage(number: int, title: str, description: str) -> None:
        console.print()
        console.print(
            Rule(f"[bold cyan]STEP {number} · {title}[/bold cyan]")
        )
        console.print(
            Panel(
                Text(description),
                border_style="blue",
                padding=(1, 2),
            )
        )

    def show_message(message: str, title: str, style: str = "green") -> None:
        console.print(
            Panel(
                Text(message),
                title=title,
                border_style=style,
                padding=(0, 2),
            )
        )

    def read_output_path(default: str) -> str:
        file_path = ask(OUTPUT_PATH_PROMPT, default).strip() or default
        if file_path.split(".")[-1] != "json":
            file_path += ".json"
        return file_path

    def read_path(prompt: str, name: str, default: str) -> str:
        value = ask(prompt.format(name=name, default=default), default)
        return value.strip() or default

    def read_k() -> int:
        try:
            return int(ask(K_PROMPT, "5"))
        except ValueError:
            show_message("Invalid number; using k=5.", "Input notice", "yellow")
            return 5

    def run_indexing() -> None:
        show_stage(1, "objects the repository", INDEXING_INTRO)
        max_chunk_size = 2000
        while True:
            max_chunk_size_input = ask(
                "Maximum chunk size in characters (1-2000)",
                "2000",
            )
            try:
                max_chunk_size = int(max_chunk_size_input)
            except ValueError:
                show_message(
                    "Enter a whole number between 1 and 2000.",
                    "Invalid chunk size",
                    "yellow",
                )
                continue
            if not 1 <= max_chunk_size <= 2000:
                show_message(
                    "Chunk size must be between 1 and 2000.",
                    "Invalid chunk size",
                    "yellow",
                )
                continue
            break
        index(max_chunk_size)
        show_message(INDEXING_OUTPUT_INFO, "objects ready")

    def run_single_search() -> None:
        question = ask(
            QUESTION_PROMPT,
            QUESTION_DEFAULT,
        ).strip() or QUESTION_DEFAULT
        k = read_k()
        output_path = read_output_path(SEARCH_PATH_DEFAULT)
        search(question, k, output_path)
        show_message(
            SEARCH_OUTPUT_INFO.format(file_path=output_path),
            "Search complete",
        )

    def run_single_answer() -> None:
        question = ask(
            QUESTION_PROMPT,
            QUESTION_DEFAULT,
        ).strip() or QUESTION_DEFAULT
        k = read_k()
        output_path = read_output_path(ANSWER_PATH_DEFAULT)
        answer(question, k, output_path)
        show_message(
            f"Answer saved to \"{output_path}\".",
            "Answer complete",
        )

    def run_single_query_pipeline() -> None:
        question = ask(
            QUESTION_PROMPT,
            QUESTION_DEFAULT,
        ).strip() or QUESTION_DEFAULT
        k = read_k()
        search_path = read_output_path(SEARCH_PATH_DEFAULT)
        answer_path = read_output_path(ANSWER_PATH_DEFAULT)
        search(question, k, search_path)
        show_message(
            SEARCH_OUTPUT_INFO.format(file_path=search_path),
            "Search complete",
        )
        answer(question, k, answer_path)
        show_message(
            f"Answer saved to \"{answer_path}\".",
            "Answer complete",
        )

    def run_evaluation_only(
        name: str,
        search_results_default: str,
        answered_dataset_default: str,
        evaluator: str,
    ) -> None:
        search_results_path = read_path(
            "Path to existing {name} search results",
            name,
            search_results_default,
        )
        answered_dataset_path = read_path(
            ANSWERED_DATASET_FILE_PROMPT,
            name,
            answered_dataset_default,
        )

        if evaluator == "code":
            show_message(
                DATASET_EVALUATION_START.format(name=name),
                "In-code evaluation",
                "cyan",
            )
            evaluate(search_results_path, answered_dataset_path)
            return

        search_results = StudentSearchResults.model_validate_json(
            Path(search_results_path).read_text(encoding="utf-8")
        )
        show_message(
            "Running the Moulinette evaluator supplied with the subject.",
            "Moulinette evaluation",
            "cyan",
        )
        evaluate_with_moulinette(
            search_results_path,
            answered_dataset_path,
            search_results.k,
        )

    def run_dataset_pipeline(
        name: str,
        unanswered_default: str,
        answered_default: str,
    ) -> None:
        k = read_k()
        unanswered_path = read_path(
            DATASET_FILE_PROMPT,
            name,
            unanswered_default,
        )
        answered_path = read_path(
            ANSWERED_DATASET_FILE_PROMPT,
            name,
            answered_default,
        )
        search_directory = read_path(
            SEARCH_DIRECTORY_PROMPT,
            name,
            DATASET_SEARCH_DIRECTORY,
        )
        answer_directory = read_path(
            ANSWER_DIRECTORY_PROMPT,
            name,
            DATASET_ANSWER_DIRECTORY,
        )

        show_message(
            DATASET_SEARCH_START.format(name=name),
            "Source retrieval",
            "cyan",
        )
        search_dataset(unanswered_path, k, search_directory)
        show_message(
            f"Questions processed for the {name} dataset.",
            "Questions complete",
        )
        show_message(
            DATASET_ANSWER_START.format(name=name),
            "Answer generation",
            "cyan",
        )
        search_results_path = str(
            Path(search_directory) / Path(unanswered_path).name
        )
        answer_dataset(search_results_path, answer_directory)
        show_message(
            f"Answers generated for the {name} dataset.",
            "Answers complete",
        )
        pause()
        show_message(
            DATASET_EVALUATION_START.format(name=name),
            "Evaluation",
            "cyan",
        )
        evaluate(search_results_path, answered_path)
        show_message(
            "Running the Moulinette evaluator supplied with the subject.",
            "Official evaluation",
            "cyan",
        )
        evaluate_with_moulinette(search_results_path, answered_path, k)
        show_message(DATASET_COMPLETE.format(name=name), "Dataset complete")

    def run_dataset_questions(
        name: str,
        unanswered_default: str,
    ) -> None:
        k = read_k()
        unanswered_path = read_path(
            DATASET_FILE_PROMPT,
            name,
            unanswered_default,
        )
        search_directory = read_path(
            SEARCH_DIRECTORY_PROMPT,
            name,
            DATASET_SEARCH_DIRECTORY,
        )
        show_message(
            DATASET_SEARCH_START.format(name=name),
            "Source retrieval",
            "cyan",
        )
        search_dataset(unanswered_path, k, search_directory)
        show_message(
            f"Questions processed for the {name} dataset.",
            "Questions complete",
        )

    def run_dataset_answers(
        name: str,
        unanswered_default: str,
    ) -> None:
        search_directory = read_path(
            SEARCH_DIRECTORY_PROMPT,
            name,
            DATASET_SEARCH_DIRECTORY,
        )
        search_results_path = str(
            Path(search_directory) / Path(unanswered_default).name
        )
        search_results_path = read_path(
            "Path to existing {name} search results",
            name,
            search_results_path,
        )
        answer_directory = read_path(
            ANSWER_DIRECTORY_PROMPT,
            name,
            DATASET_ANSWER_DIRECTORY,
        )
        show_message(
            DATASET_ANSWER_START.format(name=name),
            "Answer generation",
            "cyan",
        )
        answer_dataset(search_results_path, answer_directory)
        show_message(
            f"Answers generated for the {name} dataset.",
            "Answers complete",
        )

    def run_full_pipeline() -> None:
        """Run the eleven stages with configurable inputs and Enter confirmations."""

        def begin_full_step(number: int, title: str, description: str) -> None:
            show_stage(number, title, description)
            pause()

        def report_full_step(
            message: str,
            title: str,
            style: str = "green",
        ) -> None:
            show_message(message, title, style)
            pause()

        begin_full_step(
            1,
            "objects the repository",
            "Build/update the index from data/raw. Choose the maximum chunk size; "
            "the limit is 2000 characters.",
        )
        while True:
            try:
                chunk_size = int(ask("Maximum chunk size (1-2000)", "2000"))
                if 1 <= chunk_size <= 2000:
                    break
            except ValueError:
                pass
            show_message(
                "Enter a whole number between 1 and 2000.",
                "Invalid chunk size",
                "yellow",
            )
        index(chunk_size)
        report_full_step(
            f'{INDEXING_OUTPUT_INFO}\n\nobjects directory: "data/processed".',
            "objects ready",
        )

        begin_full_step(
            2,
            "Search for a single question",
            "Search the index for relevant sources. You can enter your own "
            "question, result count k, and output path below.",
        )
        question = ask(QUESTION_PROMPT, QUESTION_DEFAULT).strip() or QUESTION_DEFAULT
        k = read_k()
        search_path = read_output_path(SEARCH_PATH_DEFAULT)
        search(question, k, search_path)
        report_full_step(
            SEARCH_OUTPUT_INFO.format(file_path=search_path),
            "Search complete",
        )

        begin_full_step(
            3,
            "Generate an answer for a single question",
            "Retrieve sources and generate an answer. You may choose a different "
            "question, k, and answer output path.",
        )
        answer_question = ask(QUESTION_PROMPT, question).strip() or question
        answer_k = read_k()
        answer_path = read_output_path(ANSWER_PATH_DEFAULT)
        answer(answer_question, answer_k, answer_path)
        report_full_step(
            f'Answer saved to "{answer_path}".',
            "Answer complete",
        )

        docs_name, docs_unanswered_default, docs_answered_default = DATASET_WORKFLOWS[0]
        begin_full_step(
            4,
            "Process documentation dataset - questions",
            "Search the unanswered documentation questions. Choose dataset path, "
            "k, and output directory.",
        )
        docs_unanswered = read_path(
            DATASET_FILE_PROMPT, docs_name, docs_unanswered_default
        )
        docs_k = read_k()
        docs_search_directory = read_path(
            SEARCH_DIRECTORY_PROMPT, docs_name, DATASET_SEARCH_DIRECTORY
        )
        docs_search_path = str(
            Path(docs_search_directory) / Path(docs_unanswered).name
        )
        search_dataset(docs_unanswered, docs_k, docs_search_directory)
        report_full_step(
            f'Questions processed for {docs_name}. '
            f'Results saved to "{docs_search_path}".',
            "Questions complete",
        )

        begin_full_step(
            5,
            "Process documentation dataset - answers",
            f"Generate answers for the search results in \"{docs_search_path}\". "
            "Choose the output directory.",
        )
        docs_answer_directory = read_path(
            ANSWER_DIRECTORY_PROMPT, docs_name, DATASET_ANSWER_DIRECTORY
        )
        answer_dataset(docs_search_path, docs_answer_directory)
        docs_answer_path = str(
            Path(docs_answer_directory) / Path(docs_search_path).name
        )
        report_full_step(
            f'Answers generated for {docs_name}. '
            f'Output saved to "{docs_answer_path}".',
            "Answers complete",
        )

        code_name, code_unanswered_default, code_answered_default = DATASET_WORKFLOWS[1]
        begin_full_step(
            6,
            "Process code dataset - questions",
            "Search the unanswered code questions. Choose dataset path, k, and "
            "output directory.",
        )
        code_unanswered = read_path(
            DATASET_FILE_PROMPT, code_name, code_unanswered_default
        )
        code_k = read_k()
        code_search_directory = read_path(
            SEARCH_DIRECTORY_PROMPT, code_name, DATASET_SEARCH_DIRECTORY
        )
        code_search_path = str(
            Path(code_search_directory) / Path(code_unanswered).name
        )
        search_dataset(code_unanswered, code_k, code_search_directory)
        report_full_step(
            f'Questions processed for {code_name}. '
            f'Results saved to "{code_search_path}".',
            "Questions complete",
        )

        begin_full_step(
            7,
            "Process code dataset - answers",
            f"Generate answers for the search results in \"{code_search_path}\". "
            "Choose the output directory.",
        )
        code_answer_directory = read_path(
            ANSWER_DIRECTORY_PROMPT, code_name, DATASET_ANSWER_DIRECTORY
        )
        answer_dataset(code_search_path, code_answer_directory)
        code_answer_path = str(
            Path(code_answer_directory) / Path(code_search_path).name
        )
        report_full_step(
            f'Answers generated for {code_name}. '
            f'Output saved to "{code_answer_path}".',
            "Answers complete",
        )

        begin_full_step(
            8,
            "Evaluate documentation - in-code evaluator",
            "Compare documentation search results with the answered dataset "
            "using the built-in recall evaluator. Confirm or change both paths.",
        )
        docs_search_path = read_path(
            "Path to existing {name} search results",
            docs_name,
            docs_search_path,
        )
        docs_answered = read_path(
            ANSWERED_DATASET_FILE_PROMPT,
            docs_name,
            docs_answered_default,
        )
        evaluate(docs_search_path, docs_answered)
        report_full_step(
            f'In-code evaluation finished. Inputs: "{docs_search_path}" and '
            f'"{docs_answered}". Results are shown above.',
            "Documentation evaluation complete",
        )

        begin_full_step(
            9,
            "Evaluate documentation - Moulinette",
            "Run the subject-provided evaluator for the same documentation "
            "results and answered dataset.",
        )
        evaluate_with_moulinette(docs_search_path, docs_answered, docs_k)
        report_full_step(
            f'Moulinette evaluation finished for "{docs_search_path}" '
            f'against "{docs_answered}". Results are shown above.',
            "Documentation Moulinette complete",
        )

        begin_full_step(
            10,
            "Evaluate code - in-code evaluator",
            "Compare code search results with the answered dataset using the "
            "built-in recall evaluator. Confirm or change both paths.",
        )
        code_search_path = read_path(
            "Path to existing {name} search results",
            code_name,
            code_search_path,
        )
        code_answered = read_path(
            ANSWERED_DATASET_FILE_PROMPT,
            code_name,
            code_answered_default,
        )
        evaluate(code_search_path, code_answered)
        report_full_step(
            f'In-code evaluation finished. Inputs: "{code_search_path}" and '
            f'"{code_answered}". Results are shown above.',
            "Code evaluation complete",
        )

        begin_full_step(
            11,
            "Evaluate code - Moulinette",
            "Run the subject-provided evaluator for the same code results and "
            "answered dataset.",
        )
        evaluate_with_moulinette(code_search_path, code_answered, code_k)
        report_full_step(
            "The complete pipeline has finished steps 1 through 11.",
            "Complete pipeline finished",
        )

    menu = Table(
        title="Choose a pipeline stage",
        header_style="bold cyan",
        border_style="blue",
    )
    menu.add_column("Option", style="bold yellow", justify="right")
    menu.add_column("Stage", style="white")
    menu.add_row("1", "objects the repository")
    menu.add_row("2", "Search for a single question")
    menu.add_row("3", "Generate an answer for a single question")
    menu.add_row("4", "Process the documentation dataset - questions")
    menu.add_row("5", "Process the documentation dataset - answers")
    menu.add_row("6", "Process the code dataset - questions")
    menu.add_row("7", "Process the code dataset - answers")
    menu.add_row("8", "Evaluate existing documentation - in-code evaluation")
    menu.add_row("9", "Evaluate existing documentation - Moulinette evaluation")
    menu.add_row("10", "Evaluate existing code - in-code evaluation")
    menu.add_row("11", "Evaluate existing code - Moulinette evaluation")
    menu.add_row("12", "Run the complete pipeline")
    menu.add_row("0", "Exit")

    console.print(
        Panel(
            Text(
                "RAG AGAINST THE MACHINE\nSelect which stage to run",
                style="bold white",
                justify="center",
            ),
            border_style="bright_blue",
            padding=(1, 4),
        )
    )
    while True:
        console.print(menu)
        choice = Prompt.ask(
            "[bold cyan]Stage[/]",
            choices=[
                "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
                "10", "11", "12",
            ],
            default="0",
            console=console,
        )
        if choice == "0":
            show_message("Leaving the guided pipeline.", "Goodbye")
            return
        if choice == "1":
            run_indexing()
        elif choice == "2":
            run_single_search()
        elif choice == "3":
            run_single_answer()
        elif choice in {"4", "5"}:
            name, unanswered_path, _ = DATASET_WORKFLOWS[0]
            if choice == "4":
                run_dataset_questions(name, unanswered_path)
            else:
                run_dataset_answers(name, unanswered_path)
        elif choice in {"6", "7"}:
            name, unanswered_path, _ = DATASET_WORKFLOWS[1]
            if choice == "6":
                run_dataset_questions(name, unanswered_path)
            else:
                run_dataset_answers(name, unanswered_path)
        elif choice in {"8", "9", "10", "11"}:
            workflow_index = 0 if choice in {"8", "9"} else 1
            workflow = DATASET_WORKFLOWS[workflow_index]
            name, unanswered_path, answered_path = workflow
            search_results_path = str(
                Path(DATASET_SEARCH_DIRECTORY) / Path(unanswered_path).name
            )
            evaluator = "moulinette" if choice in {"9", "11"} else "code"
            run_evaluation_only(
                name,
                search_results_path,
                answered_path,
                evaluator,
            )
        elif choice == "12":
            run_full_pipeline()
        pause()