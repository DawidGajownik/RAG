import json
from pathlib import Path
from typing import Any

from ..utils import write_json
from ..models import (
    StudentSearchResultsAndAnswer,
    StudentSearchResults,
    MinimalAnswer,
    MinimalSearchResults
)

PATH = Path("data/processed/cache.json")
ANSWER = "StudentSearchResultsAndAnswer"
SEARCH = "StudentSearchResults"


class Cache:
    """Class responsible for caching already given questions."""

    def __init__(self) -> None:
        """Initialization"""
        try:
            with PATH.open("r", encoding="utf-8") as file:
                self.content = dict(json.load(file))
        except Exception:
            self.content = {}

    def query_repeated(self, query: str, k: int, answer: bool) -> Any:
        """If query was given previously, returns this query, otherwise None"""
        try:
            content = self.content[ANSWER if answer else SEARCH][query][str(k)]
            if answer:
                return MinimalAnswer.model_validate(content)
            return MinimalSearchResults.model_validate(content)
        except Exception:
            return None

    def d(self, query: str, k: int, answer: bool, path: str) -> bool:
        """
        With object name 'cache' gives condition:
        if cache.d:
        """
        student_results_type = (
            StudentSearchResultsAndAnswer
            if answer else StudentSearchResults
        )
        result = self.query_repeated(query, k, answer)
        if result:
            write_json(
                student_results_type(
                    search_results=[result],
                    k=k
                ),
                path)
            return True
        return False

    def save(
            self,
            result: StudentSearchResultsAndAnswer | StudentSearchResults,
    ) -> None:
        """Saves cache"""
        path = PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        result_type = type(result).__name__
        for res in result.search_results:
            self.content.setdefault(
                result_type, {}
            ).setdefault(
                res.question, {}
            )[str(result.k)] = res.model_dump()
        path.write_text(json.dumps(self.content, indent=2), encoding="utf-8")
