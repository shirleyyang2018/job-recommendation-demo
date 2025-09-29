import json
import numpy as np
from rank_bm25 import BM25Okapi
from src.embedding_utils import get_embedding
from src.preprocessing import clean_text

class HybridRetriever:
    def __init__(self, job_file: str, alpha: float = 0.5):
        """
        alpha: weight for semantic vs BM25 (0=only BM25, 1=only semantic)
        """
        with open(job_file, "r") as f:
            self.jobs = json.load(f)

        self.alpha = alpha

        # Preprocess
        self.corpus = [clean_text(job["description"]) for job in self.jobs]

        # BM25
        tokenized = [doc.split() for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized)

        # Semantic embeddings
        self.embeddings = [get_embedding(doc) for doc in self.corpus]

    def query(self, query: str, top_k: int = 5):
        query_clean = clean_text(query)

        # BM25 scores
        bm25_scores = self.bm25.get_scores(query_clean.split())

        # Embedding similarity
        query_vec = get_embedding(query_clean)
        semantic_scores = [
            np.dot(query_vec, emb) / (np.linalg.norm(query_vec) * np.linalg.norm(emb))
            for emb in self.embeddings
        ]

        # Hybrid score
        scores = [
            self.alpha * sem + (1 - self.alpha) * bm
            for sem, bm in zip(semantic_scores, bm25_scores)
        ]

        # Rank results
        ranked = sorted(
            zip(self.jobs, scores),
            key=lambda x: x[1],
            reverse=True
        )
        return ranked[:top_k]
