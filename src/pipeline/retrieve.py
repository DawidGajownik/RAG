"""Search indexed content and generate answers."""

from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..extras.vector import Vector
from ..extras import Cache
from ..ai import LLM
from ..tools import (
    Retriever,
)
from ..models import (
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    MinimalAnswer,
    MinimalSearchResults
)
from ..utils import (
    write_json,
    wrong_args,
    Command
)


def search(
    query: str,
    k: int = 5,
    output_path: str = "data/output/search_results/UnansweredQuestions/search.json",
) -> None:
    """Search top-k most relevant sources for given query."""
    if wrong_args(Command.SEARCH, query, k):
        return
    cache = Cache()
    if cache.d(query, k, False, output_path):
        return
    retriever = Retriever()
    vector = Vector()
    search_result = retriever.search_results(query, k, vector)
    result = StudentSearchResults(
        search_results=[search_result],
        k=k,
    )
    cache.save(result)
    write_json(result, output_path)


def search_dataset(
    dataset_path: str | None = None,
    k: int = 5,
    save_directory: str | None = None,
) -> None:
    """Search top-k most relevant sources for each given query."""
    if wrong_args(Command.SEARCH_DATASET, dataset_path, k):
        return
    assert dataset_path is not None and save_directory is not None
    dataset = RagDataset.model_validate_json(
        Path(dataset_path).read_text(encoding="utf-8")
    )
    result = StudentSearchResults(search_results=[], k=k)
    retriever = Retriever()
    vector = Vector()
    cache = Cache()
    for query in tqdm(
        dataset.rag_questions,
        desc="Searching questions",
        unit="question",
    ):
        query_repeated = cache.query_repeated(query.question, k, False)
        if query_repeated:
            result.search_results.append(
                MinimalSearchResults.model_validate(
                    query_repeated))
        else:
            search_result = retriever.search_results(
                query.question, k, vector, query.question_id
            )
            result.search_results.append(search_result)
    cache.save(result)
    write_json(result, Path(save_directory) / Path(dataset_path).name)


def answer(
    query: str,
    k: int = 5,
    output_path: str = (
        "data/output/search_results_and_answer/UnansweredQuestions/answer.json"
    ),
) -> None:
    """Search top-k most relevant sources for given query and answers on it."""
    if wrong_args(Command.ANSWER, query):
        return
    cache = Cache()
    if cache.d(query, k, True, output_path):
        return
    model = LLM()
    retriever = Retriever()
    vector = Vector()
    answer_result = retriever.answer_results(query, k, vector)
    answer_result.answer = model.answer(
        query, answer_result.retrieved_sources
    )
    result = StudentSearchResultsAndAnswer(
        search_results=[answer_result],
        k=k,
    )
    cache.save(result)
    write_json(result, output_path)


def answer_dataset(
    student_search_results_path: str | None = None,
    save_directory: str | None = None,
) -> None:
    """Answers on each question from search dataset."""
    if wrong_args(Command.ANSWER_DATASET, student_search_results_path):
        return
    assert student_search_results_path is not None and save_directory is not None
    search_dataset = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_text(encoding="utf-8")
    )
    model = LLM()
    cache = Cache()
    answer_data = StudentSearchResultsAndAnswer(
        search_results=[],
        k=search_dataset.k,
    )
    for search_result in tqdm(
        search_dataset.search_results,
        desc="Generating answers",
        unit="question",
    ):
        query_repeated = cache.query_repeated(
            search_result.question, answer_data.k, True
        )
        if query_repeated:
            answer_data.search_results.append(
                MinimalAnswer.model_validate(query_repeated))
        else:
            result = MinimalAnswer(
                **search_result.model_dump(),
                answer=model.answer(
                    search_result.question, search_result.retrieved_sources
                )
            )
            answer_data.search_results.append(result)
    cache.save(answer_data)
    write_json(
        answer_data,
        Path(save_directory) / Path(student_search_results_path).name,
    )


def search_test(
    retriever: Retriever,
    vector: Vector,
    dataset_path: str | None = None,
    k: int = 5,
    save_directory: str | None = None,
    k_rrf: int = 60,
    bm25_weight: float = 10.0,
    vector_weight: float = 1.0,
    vectors: Any | None = None
) -> None:
    """Testing search function, necessary to find best factors for rrf."""
    if wrong_args(Command.SEARCH_DATASET, dataset_path, k):
        return
    assert dataset_path is not None and save_directory is not None
    dataset = RagDataset.model_validate_json(
        Path(dataset_path).read_text(encoding="utf-8")
    )
    result = StudentSearchResults(search_results=[], k=k)

    for query in tqdm(
        dataset.rag_questions,
        desc="Searching questions",
        unit="question",
    ):
        search_result = retriever.search_results(
            query.question,
            k,
            vector,
            query.question_id,
            k_rrf,
            bm25_weight,
            vector_weight,
            vectors=vectors
        )
        result.search_results.append(search_result)
    write_json(result, Path(save_directory) / Path(dataset_path).name)
