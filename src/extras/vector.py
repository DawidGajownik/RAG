from pathlib import Path
from typing import List, Any

import torch
from sentence_transformers import SentenceTransformer, util

from ..objects import Chunk

VECTORS_PATH = 'data/processed/vectors.pt'
MODEL_NAME = "sentence-transformers/static-retrieval-mrl-en-v1"

class Vector:
    def __init__(self, model: str | None = None) -> None:
        self.model = SentenceTransformer(model or MODEL_NAME)
        if Path(VECTORS_PATH).is_file():
            #self.vectors = torch.load(VECTORS_PATH, map_location=self.model.device)
            self.vectors = None
        else:
            self.vectors = None

    @classmethod
    def index(cls, chunks: List[Chunk]) -> Any:
        """Indexing source"""
        vector = Vector(MODEL_NAME)
        chunks.sort(key=lambda c: (c.path, c.content[:50]))
        vectors = vector.model.encode(
            [c.content for c in chunks],
            convert_to_tensor=True,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        return vectors
        ##torch.save(vectors, VECTORS_PATH)

    def match(self, chunks: List[Chunk], query: str, k: int, vectors) -> List[Chunk]:
        """Get matching chunks"""
        chunks.sort(key=lambda c: (c.path, c.content[:50]))
        vectored_query = self.model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True
        )
        matched: List[Chunk] = []
        scores = util.cos_sim(vectored_query, vectors)[0]
        top_scores, top_indexes = torch.topk(scores, len(chunks))[:k]
        for score, index in zip(top_scores, top_indexes):
            chunk = chunks[index]
            chunk.vec_score = score
            matched.append(chunk)
        return matched
