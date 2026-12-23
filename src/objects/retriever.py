from typing import List
from uuid import uuid4

from ..models import MinimalSearchResults, MinimalAnswer, MinimalSource
from ..ai import LLM
from . import Chunk, Tokenizer, Token


class Retriever:
    def __init__(self) -> None:
        self.tokens = Token.from_json()
        self.chunks = Chunk.from_json()
        self.tokens_dict = Token.json_to_dict()
        self.prompt = ""
        self.prompt_tokens: List[Token] = []

    def set_prompt(self, prompt: str) -> None:
        """Sets prompt for object"""
        self.prompt = prompt
        self.prompt_tokens = Tokenizer.count_tokens_for_chunk(self.prompt, self.tokens)

    def get_retrieved_sources(self, query: str, k: int) -> List[MinimalSource]:
        """Returns top k matching chunks for given prompt in right format"""
        matched_chunks = self.find_matches(query, k=k)
        return [
            c.to_minimal_source() for c in matched_chunks
        ]

    def search_results(self,
            query: str,
            k: int,
            q_id: str | None = None,
    ) -> MinimalSearchResults:
        """Returns search result for given query and chunks"""
        self.set_prompt(query)
        matched_chunks = self.find_matches(k=k)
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
            model: LLM | None = None,
            q_id: str | None = None,
    ) -> MinimalAnswer:
        """Returns answer for given query and chunks"""
        self.set_prompt(query)
        matched_chunks = self.find_matches(k=k)
        model = LLM() if not model else model
        retrieved_sources = [
            chunk.to_minimal_source() for chunk in matched_chunks
        ]
        return MinimalAnswer(
            question_id=q_id if q_id else str(uuid4()),
            question=query,
            retrieved_sources=retrieved_sources,
            answer=model.answer(query, retrieved_sources)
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
        scored_chunks = []
        prompt_terms = {
            token.content: token.count for token in prompt_tokens
        }

        for chunk, doc_len in zip(self.chunks, chunk_lengths):
            score = 0.0
            for content, tf in chunk.tokens.items():
                if content not in (self.tokens_dict.keys()):
                    raise RuntimeError (f"Wrong token \"{content}\" in {chunk.path_output}. This token doesn't exist in global tokens dictionary. Nice try evaluator :).")
                query_tf = prompt_terms.get(content)
                if query_tf is not None:
                    idf = self.tokens_dict[content]
                    numerator = tf * (k1 + 1)
                    denominator = tf + k1 * (1 - b + b * (doc_len / avg_len))
                    score += query_tf * idf * (numerator / denominator)

            if score > 0.0:
                scored_chunks.append((score, chunk))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        top_k_chunks = [chunk for _, chunk in scored_chunks[:k]]

        return top_k_chunks