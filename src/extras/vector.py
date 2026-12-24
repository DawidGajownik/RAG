from typing import List

import torch
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm

from ..objects import Chunk


class Vector:
    def __init__(self):
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


    @classmethod
    def index(cls, chunks: List[Chunk]):
        """Indexing source"""
        vector = Vector()
        chunks.sort(key=lambda c: c.path)
        # for i, c in enumerate(chunks):
        #     if i < 20:
        #         print(c.path)
        #         print(c.start)
        #         print(c.end)
        vectors = vector.model.encode(
            [c.content for c in chunks],
            convert_to_tensor=True,
            show_progress_bar=True
        )
        torch.save(vectors, "data/processed/vectors.pt")

    def match(self, chunks: List[Chunk], query, k) -> List[Chunk]:
        """Get matching chunks"""
        chunks.sort(key=lambda c: c.path)
        # for i, c in enumerate(chunks):
        #     if i < 20:
        #         print(c.path)
        #         print(c.start)
        #         print(c.end)
        vectored_query = self.model.encode(
            query,
            convert_to_tensor=True
        )
        vectors = torch.load('data/processed/vectors.pt', map_location=self.model.device)
        scores = util.cos_sim(vectored_query, vectors)[0]
        top_indices = torch.topk(scores, k=min(k, len(chunks))).indices.tolist()
        return [chunks[i] for i in top_indices]