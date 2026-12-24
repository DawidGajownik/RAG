"""Rank indexed chunks against query tokens."""

from typing import List, Any
from uuid import uuid4

from ..extras.vector import Vector
from .chunker import Chunker
from ..models import MinimalSearchResults, MinimalAnswer, MinimalSource
from ..objects import Chunk, Token
from .tokenizer import Tokenizer


def _key(chunk: Chunk) -> str:
    return f"{chunk.path.as_posix()}_{chunk.start}_{chunk.end}"


class Retriever:
    """Retrieve the most relevant chunks from the saved index."""

    def __init__(self) -> None:
        """Initialization"""
        self.tokens = Tokenizer.from_json()
        self.chunks = Chunker.from_json()
        self.tokens_dict = Tokenizer.json_to_dict()
        self.prompt_tokens: List[Token] = []

    def _rrf_fuse(
        self,
        top_k: int,
        query: str,
        vector: Vector,
        k: int = 60,
        bm25_weight: float = 9,
        vector_weight: float = 1.0,
        vectors: Any | None = None
    ) -> List[Chunk]:
        """
        Method combining two ways of matching chunks into one result.
        Example:
             - we want best 5 chunks
             - we take best 20 chunks from bm25 matching
             - we take best 20 chunks from vector matching
             - for each chunk we calculate one score based on those rankings
             - function returns 5 best scored chunks
        """
        bm25_chunks = self.find_matches(query, k=top_k*4)
        vec_chunks = vector.match(self.chunks, query, top_k*4, vectors)
        scores: dict[str, float] = {}
        chunks_by_key: dict[str, Chunk] = {}
        for rank, chunk in enumerate(bm25_chunks, start=1):
            chunk_key = _key(chunk)
            chunks_by_key.setdefault(chunk_key, chunk)
            scores[chunk_key] = scores.get(chunk_key, 0.0) + bm25_weight / (k + rank)

        for rank, chunk in enumerate(vec_chunks, start=1):
            chunk_key = _key(chunk)
            chunks_by_key.setdefault(chunk_key, chunk)
            scores[chunk_key] = scores.get(chunk_key, 0.0) + vector_weight / (k + rank)

        ranked_keys = sorted(scores, key=lambda key: scores[key], reverse=True)[:top_k]
        return [chunks_by_key[chunk_key] for chunk_key in ranked_keys]

    def set_prompt(self, prompt: str) -> None:
        """Sets prompt for object"""
        self.prompt_tokens = Tokenizer.count_tokens_for_chunk(prompt, self.tokens)

    def get_retrieved_sources(
            self,
            query: str,
            k: int,
            vector: Vector
    ) -> List[MinimalSource]:
        """Returns top k matching chunks for given prompt in right format"""
        matched_chunks = self._rrf_fuse(k, query, vector)
        return [
            c.to_minimal_source() for c in matched_chunks
        ]

    def search_results(
            self,
            query: str,
            k: int,
            vector: Vector,
            q_id: str | None = None,
            k_rrf: int = 60,
            bm25_weight: float = 9.0,
            vector_weight: float = 1.0,
            vectors: Any | None = None
    ) -> MinimalSearchResults:
        """Returns search result for given query and chunks"""
        matched_chunks = self._rrf_fuse(
            k, query, vector,
            k=k_rrf,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            vectors=vectors
        )
        return MinimalSearchResults(
            question_id=q_id if q_id else str(uuid4()),
            question=query,
            retrieved_sources=[
                chunk.to_minimal_source() for chunk in matched_chunks
            ],
        )

    def answer_results(
            self,
            query: str,
            k: int,
            vector: Vector,
            q_id: str | None = None,
    ) -> MinimalAnswer:
        """Returns answer for given query and chunks"""
        matched_chunks = self._rrf_fuse(k, query, vector)
        retrieved_sources = [
            chunk.to_minimal_source() for chunk in matched_chunks
        ]
        return MinimalAnswer(
            question_id=q_id if q_id else str(uuid4()),
            question=query,
            retrieved_sources=retrieved_sources,
            answer=""
        )

    def find_matches(
        self, prompt: str | None = None, k: int = 5, k1: float = 1.5, b: float = 0.75
    ) -> List[Chunk]:
        """Returns top k matching chunks for given prompt"""
        if not self.chunks:
            return []
        if k <= 0:
            return []

        chunk_lengths = [sum(chunk.tokens.values()) for chunk in self.chunks]
        avg_len = sum(chunk_lengths) / len(self.chunks) if self.chunks else 1.0
        prompt_tokens = self.prompt_tokens
        if prompt:
            prompt_tokens = Tokenizer.count_tokens_for_chunk(prompt, self.tokens)
        prompt_terms = {
            token.content: token.count for token in prompt_tokens
        }

        for chunk, doc_len in zip(self.chunks, chunk_lengths):
            score = 0.0
            for content, tf in chunk.tokens.items():
                if content not in (self.tokens_dict.keys()):
                    raise RuntimeError(
                        f"Wrong token \"{content}\" in {chunk.path_output}. "
                        f"This token doesn't exist in global tokens dictionary. "
                        f"Nice try evaluator :).")
                query_tf = prompt_terms.get(content)
                if query_tf is not None:
                    idf = self.tokens_dict[content]
                    numerator = tf * (k1 + 1)
                    denominator = tf + k1 * (1 - b + b * (doc_len / avg_len))
                    score += query_tf * idf * (numerator / denominator)
            chunk.bm25_score = score
        sorted_chunks = sorted(
            [c for c in self.chunks if c.bm25_score > 0.0],
            key=lambda c: c.bm25_score,
            reverse=True
        )
        return sorted_chunks[:k]
