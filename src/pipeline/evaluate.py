"""Evaluate retrieval results against labeled datasets."""

import subprocess
from pathlib import Path
from typing import Tuple, List, Any

from utils.cli_utils import Command
from ..models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from ..utils import wrong_args


def __minimal_search_result_from_question_id(
    question_id: str,
    search_dataset: StudentSearchResults,
) -> MinimalSearchResults | None:
    """Returns MinimalSearchResult by given question id."""
    for sr in search_dataset.search_results:
        if question_id == sr.question_id:
            return sr
    return None


def __at_least_five_procent(source_a: MinimalSource, source_b: MinimalSource) -> bool:
    """Check is there at least 5% characters range coverage in two given sources"""
    len_a = source_a.last_character_index - source_a.first_character_index
    len_b = source_b.last_character_index - source_b.first_character_index
    start = max(source_a.first_character_index, source_b.first_character_index)
    end = min(source_a.last_character_index, source_b.last_character_index)
    overlap = end - start
    union = len_a + len_b - overlap
    coverage = overlap / union if union > 0 else 0
    return coverage >= 0.05


def __source_matches(source: MinimalSource, sources: List[MinimalSource]) -> List[int]:
    """Checks if the given search result matches expected search result."""
    matches = []
    for i, s in enumerate(sources):
        if source.file_path == s.file_path:
            if __at_least_five_procent(source, s):
                matches.append(i)
    return matches


def __hot_or_not(
        msr: MinimalSearchResults, q: AnsweredQuestion, k: int
        ) -> Tuple[float, float, float, float, float]:
    """Checks if the given search results matches expected search result."""
    matched_1: set[int] = set()
    matched_3: set[int] = set()
    matched_5: set[int] = set()
    matched_10: set[int] = set()
    matched: set[int] = set()
    for i, source in enumerate(msr.retrieved_sources, start=1):
        if isinstance(q, AnsweredQuestion):
            matches = __source_matches(source, q.sources)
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
    """Runs the Recall@k evaluation"""
    if wrong_args(
            Command.EVALUATE,
            student_search_results_path,
            dataset_path,
    ):
        return

    search_dataset = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_text(encoding="utf-8")
    )
    repo_dataset = RagDataset.model_validate_json(
        Path(dataset_path).read_text(encoding="utf-8")
    )
    matched_1 = 0.0
    matched_3 = 0.0
    matched_5 = 0.0
    matched_10 = 0.0
    matched = 0.0
    questions = [
        q for q in repo_dataset.rag_questions
        if isinstance(q, AnsweredQuestion) and q.sources and q.question_id
    ]
    if len(questions) < 1:
        print("No questions")
        return
    for q in questions:
        msr = __minimal_search_result_from_question_id(q.question_id, search_dataset)
        if msr is not None:
            results = __hot_or_not(msr, q, search_dataset.k)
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


def evaluate_test(
    student_search_results_path: str,
    dataset_path: str,
) -> tuple[Any, Any, Any, Any, float | int] | None:
    """Runs the Recall@k evaluation"""
    if wrong_args(
            Command.EVALUATE,
            student_search_results_path,
            dataset_path,
    ):
        return

    search_dataset = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_text(encoding="utf-8")
    )
    repo_dataset = RagDataset.model_validate_json(
        Path(dataset_path).read_text(encoding="utf-8")
    )
    matched_1 = 0.0
    matched_3 = 0.0
    matched_5 = 0.0
    matched_10 = 0.0
    matched = 0.0
    questions = [
        q for q in repo_dataset.rag_questions
        if isinstance(q, AnsweredQuestion) and q.sources and q.question_id
    ]
    if len(questions) < 1:
        print("No questions")
        return
    for q in questions:
        msr = __minimal_search_result_from_question_id(q.question_id, search_dataset)
        if msr is not None:
            results = __hot_or_not(msr, q, search_dataset.k)
            matched_1 += results[0]
            matched_3 += results[1]
            matched_5 += results[2]
            matched_10 += results[3]
            matched += results[4]

    total = len(questions)
    return (
        matched_1 / total if search_dataset.k >= 1 else None,
        matched_3 / total if search_dataset.k >= 3 else None,
        matched_5 / total if search_dataset.k >= 5 else None,
        matched_10 / total if search_dataset.k >= 10 else None,
        matched / total,
    )