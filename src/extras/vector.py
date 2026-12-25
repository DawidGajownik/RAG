from pathlib import Path
from typing import List

import torch
from sentence_transformers import SentenceTransformer, util

from ..objects import Chunk


MODELS = [
    "minishlab/potion-base-8M",             # 0.45 docs
    "minishlab/potion-science-32M",         # 0.39 docs
    "minishlab/potion-code-16M-v2",         # 0.34 code 0.36 doc
    "sentence-transformers/static-"
    "similarity-mrl-multilingual-v1",       # 0.42 docs
    "sarthak1/codemalt",                    # 0.41 docs
    "hotchpotch/bekko-static-embedding-v1",  # 0.4 docs
    "minishlab/M2V_base_glove",             # 0.42 docs
]

VECTORS_PATH = 'data/processed/vectors.pt'

MODEL_NAME = MODELS[2]


class Vector:
    def __init__(self, model: str | None = None) -> None:
        self.model = SentenceTransformer(model if model else MODEL_NAME)
        if Path(VECTORS_PATH).is_file():
            self.vectors = torch.load(
                VECTORS_PATH,
                map_location=self.model.device
            )
        else:
            self.vectors = None

    @classmethod
    def index(cls, chunks: List[Chunk]) -> None:
        """Indexing source"""
        vector = Vector()
        chunks.sort(key=lambda c: (c.path, c.content[:50]))
        vectors = vector.model.encode(
            [c.content for c in chunks],
            convert_to_tensor=True,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        torch.save(vectors, VECTORS_PATH)

    def index_test(self, chunks: List[Chunk]) -> None:
        """Indexing source test"""
        chunks.sort(key=lambda c: (c.path, c.content[:50]))
        vectors = self.model.encode(
            [c.content for c in chunks],
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        self.vectors = vectors

    def match(self, chunks: List[Chunk], query: str, k: int) -> List[Chunk]:
        """Get matching chunks"""
        chunks.sort(key=lambda c: (c.path, c.content[:50]))
        vectored_query = self.model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True
        )
        matched: List[Chunk] = []
        try:
            scores = util.cos_sim(vectored_query, self.vectors)[0]
        except RuntimeError:
            raise RuntimeError("Something wrong with matrix comparison.")
        top_scores, top_indexes = torch.topk(scores, len(chunks))[:k]
        for score, index in zip(top_scores, top_indexes):
            chunk = chunks[index]
            chunk.vec_score = score
            matched.append(chunk)
        return matched
