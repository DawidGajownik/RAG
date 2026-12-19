from pathlib import Path
from typing import Dict
from uuid import uuid4

from tqdm import tqdm

from ..objects import Chunk, LLM, Token, write_json
from ..models import (
    MinimalAnswer,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .cli_utils import check_required_arguments


def load_model() -> tuple[LLM, Dict]:
    model = LLM(Token.from_json(), Chunk.from_json())
    tokens = Token.json_to_dict()
    return model, tokens


def get_results(
    tokens: Dict,
    model: LLM,
    query: str,
    k: int,
    q_id: str | None = None,
) -> MinimalSearchResults:
    model.set_prompt(query)
    matched_chunks = model.find_matches(tokens, k=k)
    return MinimalSearchResults(
        question_id=q_id if q_id else str(uuid4()),
        question=query,
        retrieved_sources=[
            chunk.to_minimal_source() for chunk in matched_chunks
        ],
    )


def answer(
    query: str | None = None,
    k: int = 5,
    output_path: str = (
        "data/output/search_results_and_answer/UnansweredQuestions/answer.json"
    ),
) -> None:
    if not check_required_arguments(
        "answer",
        {"query": query},
        "answer QUERY [--k K] [--output_path PATH]",
    ):
        return
    query = query or ""
    model, tokens = load_model()
    model.set_prompt(query)
    matched_chunks = model.find_matches(tokens, k=k)
    retrieved_sources = [
        chunk.to_minimal_source() for chunk in matched_chunks
    ]
    answer_result = MinimalAnswer(
        question_id=str(uuid4()),
        question=query,
        retrieved_sources=retrieved_sources,
        answer=model.answer(model.build_prompt(retrieved_sources)),
    )
    result = StudentSearchResultsAndAnswer(
        search_results=[answer_result],
        k=k,
    )
    write_json(result, output_path)


def search(
    query: str | None = None,
    k: int = 5,
    output_path: str = "data/output/search_results/UnansweredQuestions/search.json",
) -> None:
    if not check_required_arguments(
        "search",
        {"query": query},
        "search QUERY [--k K] [--output_path PATH]",
    ):
        return
    query = query or ""
    model, tokens = load_model()
    search_result = get_results(tokens, model, query, k)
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
    if not check_required_arguments(
        "search_dataset",
        {"dataset_path": dataset_path, "save_directory": save_directory},
        "search_dataset DATASET_PATH --k K --save_directory DIRECTORY",
    ):
        return
    assert dataset_path is not None and save_directory is not None
    model, tokens = load_model()
    dataset = RagDataset.model_validate_json(
        Path(dataset_path).read_text(encoding="utf-8")
    )
    result = StudentSearchResults(search_results=[], k=k)

    for question in tqdm(
        dataset.rag_questions,
        desc="Searching questions",
        unit="question",
    ):
        search_result = get_results(
            tokens,
            model,
            question.question,
            k,
            question.question_id,
        )
        result.search_results.append(search_result)

    write_json(result, Path(save_directory) / Path(dataset_path).name)


def answer_dataset(
    student_search_results_path: str | None = None,
    save_directory: str | None = None,
) -> None:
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
    model = LLM(Token.from_json(), Chunk.from_json())
    search_dataset = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_text(encoding="utf-8")
    )
    answer_data = StudentSearchResultsAndAnswer(
        search_results=[],
        k=search_dataset.k,
    )

    for search_result in tqdm(
        search_dataset.search_results,
        desc="Generating answers",
        unit="question",
    ):
        model.set_prompt(search_result.question)
        answer_data.search_results.append(MinimalAnswer(
            question_id=search_result.question_id,
            question=search_result.question,
            retrieved_sources=search_result.retrieved_sources,
            answer=model.answer(
                model.build_prompt(search_result.retrieved_sources)
            ),
        ))

    write_json(
        answer_data,
        Path(save_directory) / Path(student_search_results_path).name,
    )
