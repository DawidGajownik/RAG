"""Core application entry point."""
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Tuple, List, Dict, Any
from uuid import uuid4
from Index import Chunk, ChunkManager, JsonUtils, LLM, Token
from Index.tokenizer import Tokenizer
import fire
from pydantic import BaseModel
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from tqdm import tqdm
from models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion
)
from show_messages import (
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


def write_json(content: BaseModel, output_path) -> None:
    output_json = json.dumps(content.model_dump(), indent=2)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output_json, encoding="utf-8")

def save_index_manifest(chunk_size: int, overlap: int, raw_dir: Path, dir: Path) -> None:
    def get_hash(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    files = {
        file.as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(raw_dir.rglob("*"))
        if file.is_file()
    }

    index_manifest = {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "files": files,
    }

    with open(str(dir/"index_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(index_manifest, f, ensure_ascii=False, indent=4)

def index(max_chunk_size: int = 2000) -> None:
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = min(int(max_chunk_size), 2000)
    if int(max_chunk_size) > 2000:
        print("Max chunk size lowered to 2000")

    overlap = max(int(chunk_size / 4), 1)
    chunks = ChunkManager.files_to_chunks(min(chunk_size, 2000), overlap, "data/raw")
    tokens = Tokenizer.count_each_token(chunks)
    ChunkManager.set_tokens(tokens, chunks)

    JsonUtils.save_tokens_to_json(tokens, str(processed_dir / "tokens.json"))
    JsonUtils.save_chunks_by_file(
        chunks,
        str(processed_dir / "chunks"),
    )
    save_index_manifest(chunk_size, overlap, Path("data/raw"), processed_dir)

def llm() -> None:
    print("llm")
    model = LLM(Token.from_json(), Chunk.from_json())
    while 1:
        model.get_prompt()
        matched_chunks = model.find_matches()
        sources = [chunk.to_minimal_source() for chunk in matched_chunks]
        big_prompt = model.build_prompt_2(sources)
        print(model.answer(big_prompt))


def answer(
    query: str,
    k: int = 5,
    output_path: str = (
        "data/output/search_results_and_answer/UnansweredQuestions/answer.json"
    ),
) -> None:
    model = LLM(Token.from_json(), Chunk.from_json())
    model.set_prompt(query)
    matched_chunks = model.find_matches(k = k)
    retrieved_sources = [
        chunk.to_minimal_source() for chunk in matched_chunks
    ]
    answer_result = MinimalAnswer(
        question_id=str(uuid4()),
        question=query,
        retrieved_sources=retrieved_sources,
        answer=model.answer(model.build_prompt_2(retrieved_sources))
    )
    result = StudentSearchResultsAndAnswer(
        search_results=[answer_result],
        k=k
    )
    write_json(result, output_path)


def get_results(model: LLM, query: str, k: int, q_id: str | None = None) -> MinimalSearchResults:
    model.set_prompt(query)
    matched_chunks = model.find_matches(k = k)
    search_result = MinimalSearchResults(
        question_id=q_id if q_id else str(uuid4()),
        question=query,
        retrieved_sources=[
            chunk.to_minimal_source() for chunk in matched_chunks
        ],
    )
    return search_result


def search(
    query: str,
    k: int = 5,
    output_path: str = "data/output/search_results/UnansweredQuestions/search.json",
) -> None:
    model = LLM(Token.from_json(), Chunk.from_json())
    search_result = get_results(model, query, k)
    result = StudentSearchResults(
        search_results=[search_result],
        k=k
    )
    write_json(result, output_path)


def search_dataset(
    dataset_path: str,
    k: int,
    save_directory: str,
) -> None:
    model = LLM(Token.from_json(), Chunk.from_json())
    dataset = RagDataset.model_validate_json(Path(dataset_path).read_text(encoding="utf-8"))
    result = StudentSearchResults(
            search_results=[],
            k=k
        )
    for q in tqdm(
        dataset.rag_questions,
        desc="Searching questions",
        unit="question",
    ):
        search_result = get_results(model, q.question, k, q.question_id)
        result.search_results.append(search_result)
    write_json(result, Path(save_directory) / Path(dataset_path).name)

    
def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
) -> None:
    model = LLM(Token.from_json(), Chunk.from_json())
    search_dataset = StudentSearchResults.model_validate_json(Path(student_search_results_path).read_text(encoding="utf-8"))
    answer_data = StudentSearchResultsAndAnswer(
        search_results=[],
        k=search_dataset.k,
    )
    for s in tqdm(
        search_dataset.search_results,
        desc="Generating answers",
        unit="question",
    ):
        model.set_prompt(s.question)
        answer_data.search_results.append(MinimalAnswer(
            question_id=s.question_id,
            question=s.question,
            retrieved_sources=s.retrieved_sources,
            answer=model.answer(model.build_prompt_2(s.retrieved_sources))
        ))
    write_json(answer_data, Path(save_directory) / Path(student_search_results_path).name)


def minimal_search_result_from_question_id(question_id: str, search_dataset: StudentSearchResults) -> MinimalSearchResults | None:
    for sr in search_dataset.search_results:
        if question_id == sr.question_id:
            return sr
    return None


def at_least_five_procent(source_a: MinimalSource, source_b: MinimalSource) -> bool:
    len_a = source_a.last_character_index - source_a.first_character_index
    len_b = source_b.last_character_index - source_b.first_character_index
    start = max(source_a.first_character_index, source_b.first_character_index)
    end = min(source_a.last_character_index, source_b.last_character_index)
    overlap = end - start
    union = len_a + len_b - overlap
    coverage = overlap / union if union > 0 else 0
    return coverage >= 0.05


def source_matches(source: MinimalSource, sources: List[MinimalSource]) -> List[int]:
    matches = []
    for i, s in enumerate(sources):
        if source.file_path == s.file_path:
            if at_least_five_procent(source, s):
                matches.append(i)
    return matches


def hot_or_not(
        msr: MinimalSearchResults, q: AnsweredQuestion | UnansweredQuestion, k: int
        ) -> Tuple[float, float, float, float, float]:
    matched_1: set[int] = set()
    matched_3: set[int] = set()
    matched_5: set[int] = set()
    matched_10: set[int] = set()
    matched: set[int] = set()
    for i, source in enumerate(msr.retrieved_sources, start=1):
        if q.__class__ == AnsweredQuestion:
            matches = source_matches(source, q.sources)
            if i == 1:
                matched_1.update(matches)
                matched_3.update(matches)
                matched_5.update(matches)
                matched_10.update(matches)
            elif i <= 3:
                matched_3.update(matches)
                matched_5.update(matches)
                matched_10.update(matches)
            elif i <= 5:
                matched_5.update(matches)
                matched_10.update(matches)
            elif i <= 10:
                matched_10.update(matches)
            if i <= k:
                matched.update(matches)
    total_sources = len(q.sources)
    return (
        len(matched_1) / total_sources,
        len(matched_3) / total_sources,
        len(matched_5) / total_sources,
        len(matched_10) / total_sources,
        len(matched) / total_sources,
    )


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    search_dataset = StudentSearchResults.model_validate_json(Path(student_search_results_path).read_text(encoding="utf-8"))
    repo_dataset = RagDataset.model_validate_json(Path(dataset_path).read_text(encoding="utf-8"))
    matched_1 = 0.0
    matched_3 = 0.0
    matched_5 = 0.0
    matched_10 = 0.0
    matched = 0.0
    questions = [
        q for q in repo_dataset.rag_questions if isinstance(q, AnsweredQuestion) and q.sources and q.question_id
    ]
    if len(questions) < 1:
        print("No questions")
        return
    for q in questions:
        msr = minimal_search_result_from_question_id(q.question_id, search_dataset)
        if msr is not None:
            results = hot_or_not(msr, q, search_dataset.k)
            matched_1 += results[0]
            matched_3 += results[1]
            matched_5 += results[2]
            matched_10 += results[3]
            matched += results[4]
    print("Recall@1", matched_1/len(questions)) if search_dataset.k > 1 else None
    print("Recall@3", matched_3/len(questions)) if search_dataset.k > 3 else None
    print("Recall@5", matched_5/len(questions)) if search_dataset.k > 5 else None
    print("Recall@10", matched_10/len(questions)) if search_dataset.k > 10 else None
    print(f"Recall@{search_dataset.k}", matched/len(questions))


def evaluate_with_moulinette(
    student_search_results_path: str,
    dataset_path: str,
    k: int,
    max_context_length: int = 2000,
) -> None:
    """Run the subject-provided evaluator on student search results."""
    subprocess.run(
        [
            "./moulinette",
            "evaluate_student_search_results",
            student_search_results_path,
            dataset_path,
            "--k",
            str(k),
            "--max_context_length",
            str(max_context_length),
        ],
        check=True,
    )


def show() -> None:
    console = Console()

    def ask(prompt: str, default: str | None = None) -> str:
        return Prompt.ask(
            f"[bold cyan]{prompt}[/]",
            default=default,
            console=console,
        )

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
        show_stage(1, "Index the repository", INDEXING_INTRO)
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
        show_message(INDEXING_OUTPUT_INFO, "Index ready")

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
        run_indexing()
        run_single_query_pipeline()
        for name, unanswered_path, answered_path in DATASET_WORKFLOWS:
            run_dataset_pipeline(name, unanswered_path, answered_path)

    menu = Table(
        title="Choose a pipeline stage",
        header_style="bold cyan",
        border_style="blue",
    )
    menu.add_column("Option", style="bold yellow", justify="right")
    menu.add_column("Stage", style="white")
    menu.add_row("1", "Index the repository")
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
            choices=["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"],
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


def main() -> None:
    """Run the application."""
    fire.Fire({
        "index": index,
        "search": search,
        "llm": llm,
        "answer": answer,
        "search_dataset": search_dataset,
        "answer_dataset": answer_dataset,
        "evaluate": evaluate,
        "show": show
    })
