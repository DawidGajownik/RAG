"""Tokenize text and calculate corpus token statistics."""

import json
import re
from collections import Counter
from pathlib import Path
from typing import List, TYPE_CHECKING, Dict

from ..utils import load_records_from_json
from ..objects.token import Token
from tqdm import tqdm

if TYPE_CHECKING:
    from objects.chunk import Chunk


def _tokenize(
        text: str
) -> List[str]:
    """
    Divide string to tokens using by spaces, and camel case.
    """
    _CAMEL_1 = re.compile(r"([a-z0-9])([A-Z])")
    _CAMEL_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
    _TOKEN_RE = re.compile(r"[a-z0-9]+")
    text = _CAMEL_1.sub(r"\1 \2", text)
    text = _CAMEL_2.sub(r"\1 \2", text)
    return [
        w for w in _TOKEN_RE.findall(text.lower())
        if len(w) > 1
    ]


class Tokenizer:
    """Provide tokenization and corpus-frequency operations."""

    @classmethod
    def count_each_token(
            cls,
            chunks: List["Chunk"]
    ) -> List[Token]:
        """
        Counts each token for each chunk. Counter() is kind of Dict,
        but it also counts how many times element appears in collection.
        .most_common method sorts the collection.
        """
        doc_freq: Counter = Counter()

        for chunk in tqdm(
            chunks,
            desc="Counting token frequencies",
            unit=" chunk",
        ):
            if len(chunk.content) > 0:
                unique_words = set(_tokenize(chunk.content))
                doc_freq.update(unique_words)
            else:
                doc_freq.update(chunk.tokens.keys())
        return [Token(word, count, len(chunks))
                for word, count in doc_freq.most_common()]

    @classmethod
    def count_tokens_for_chunk(
            cls,
            chunk: str,
            tokens: List[Token]
    ) -> List[Token]:
        """Counts how many times token appears in chunk."""
        token_map = {t.content: t for t in tokens}
        term_freq = Counter(_tokenize(chunk))
        chunk_tokens: List[Token] = []
        for content, tf in term_freq.most_common():
            if content in token_map:
                global_token = token_map[content]
                chunk_tokens.append(
                    Token(
                        content=content,
                        count=tf,
                        idf=global_token.idf)
                )
        return chunk_tokens

    @classmethod
    def from_json(
            cls, json_path: str | Path = "data/processed/tokens.json"
    ) -> List[Token]:
        """Load token objects from the processed index JSON file."""
        try:
            with Path(json_path).open("r", encoding="utf-8") as file:
                data = json.load(file)
            tokens: List[Token] = []

            if isinstance(data, dict):
                for content, idf in data.items():
                    if not isinstance(content, str) or not isinstance(
                            idf, (int, float)
                    ) or isinstance(idf, bool):
                        raise ValueError(
                            f"Invalid token record in {json_path}")
                    tokens.append(Token(content, 0, idf=float(idf)))
                return tokens

            if not isinstance(data, list):
                raise ValueError(f"Expected a JSON object in {json_path}")

            for index, record in enumerate(load_records_from_json(json_path)):
                content = record.get("content")
                count = record.get("count")
                idf = record.get("idf")
                if (
                        not isinstance(content, str)
                        or not isinstance(count, int)
                        or isinstance(count, bool)
                        or not isinstance(idf, (int, float))
                        or isinstance(idf, bool)
                ):
                    raise ValueError(
                        f"Invalid token record at index {index} in {json_path}"
                    )
                tokens.append(Token(content, count, idf=float(idf)))

            return tokens
        except Exception:
            return []

    @classmethod
    def json_to_dict(
        cls, json_path: str | Path = "data/processed/tokens.json"
    ) -> Dict:
        """Reads tokens.json and returns it as a dict"""
        try:
            with Path(json_path).open("r", encoding="utf-8") as file:
                data = json.load(file)
            return dict(data)
        except Exception:
            return {}
