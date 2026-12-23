from pathlib import Path
from tqdm import tqdm
from ..ai import LLM
from ..objects import write_json, Retriever
from ..models import (
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .cli_utils import check_required_arguments


def search(
    query: str,
    k: int = 5,
    output_path: str = "data/output/search_results/UnansweredQuestions/search.json",
) -> None:
    """Search top-k most relevant sources for given query."""
    if not check_required_arguments(
        "search",
        {"query": query},
        "search QUERY [--k K] [--output_path PATH]",
    ):
        return
    retriever = Retriever()
    search_result = retriever.search_results(query, k)
    result = StudentSearchResults(
        search_results=[search_result],
        k=k,
    )
    write_json(result, output_path)


def search_dataset(
    dataset_path: str | None = None,
    k: int = 5,
    save_directory: str | None = None,
) -> None:
    """Search top-k most relevant sources for each given query."""
    if not check_required_arguments(
        "search_dataset",
        {"dataset_path": dataset_path, "save_directory": save_directory},
        "search_dataset DATASET_PATH --k K --save_directory DIRECTORY",
    ):
        return
    assert dataset_path is not None and save_directory is not None
    dataset = RagDataset.model_validate_json(
        Path(dataset_path).read_text(encoding="utf-8")
    )
    result = StudentSearchResults(search_results=[], k=k)
    retriever = Retriever()
    for query in tqdm(
        dataset.rag_questions,
        desc="Searching questions",
        unit="question",
    ):
        search_result = retriever.search_results(query.question, k, query.question_id)
        result.search_results.append(search_result)
    write_json(result, Path(save_directory) / Path(dataset_path).name)


def answer(
    query: str,
    k: int = 5,
    output_path: str = (
        "data/output/search_results_and_answer/UnansweredQuestions/answer.json"
    ),
) -> None:
    """Search top-k most relevant sources for given query and answers on it."""
    if not check_required_arguments(
        "answer",
        {"query": query},
        "answer QUERY [--k K] [--output_path PATH]",
    ):
        return
    retriever = Retriever()
    answer_result = retriever.answer_results(query, k)
    result = StudentSearchResultsAndAnswer(
        search_results=[answer_result],
        k=k,
    )
    write_json(result, output_path)


def answer_dataset(
    student_search_results_path: str | None = None,
    save_directory: str | None = None,
) -> None:
    """Search top-k most relevant sources for each given query and answers on it."""
    if not check_required_arguments(
        "answer_dataset",
        {
            "student_search_results_path": student_search_results_path,
            "save_directory": save_directory,
        },
        "answer_dataset STUDENT_SEARCH_RESULTS_PATH --save_directory DIRECTORY",
    ):
        return
    assert student_search_results_path is not None and save_directory is not None
    search_dataset = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_text(encoding="utf-8")
    )
    retriever = Retriever()
    model = LLM()

    answer_data = StudentSearchResultsAndAnswer(
        search_results=[],
        k=search_dataset.k,
    )

    for search_result in tqdm(
        search_dataset.search_results,
        desc="Generating answers",
        unit="question",
    ):
        answer_data.search_results.append(
            retriever.answer_results(
                search_result.question,
                answer_data.k,
                model
            )
        )

    write_json(
        answer_data,
        Path(save_directory) / Path(student_search_results_path).name,
    )
