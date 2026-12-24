from pathlib import Path
from typing import List

import torch
from sentence_transformers import SentenceTransformer, util

from ..objects import Chunk

VECTORS_PATH = 'data/processed/vectors.pt'
MODEL_NAME = "ibm-granite/granite-embedding-small-english-r2"

class Vector:
    def __init__(self) -> None:
        self.model = SentenceTransformer(MODEL_NAME)
        if Path(VECTORS_PATH).is_file():
            self.vectors = torch.load(VECTORS_PATH, map_location=self.model.device)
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
            normalize_embeddings=True,
            batch_size=16
        )
        torch.save(vectors, VECTORS_PATH)

    def match(self, chunks: List[Chunk], query: str, k: int) -> List[Chunk]:
        """Get matching chunks"""
        chunks.sort(key=lambda c: (c.path, c.content[:50]))
        vectored_query = self.model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True
        )
        matched: List[Chunk] = []
        scores = util.cos_sim(vectored_query, self.vectors)[0]
        top_scores, top_indexes = torch.topk(scores, len(chunks))[:k]
        for score, index in zip(top_scores, top_indexes):
            chunk = chunks[index]
            chunk.vec_score = score
            matched.append(chunk)
        return matched
