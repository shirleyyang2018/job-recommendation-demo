from sklearn.metrics import ndcg_score
import numpy as np
from typing import List, Tuple

# -----------------------------
# Metrics functions
# -----------------------------
def precision_at_k(relevance: List[int], k: int) -> float:
    """Binary relevance: proportion of relevant items in top-K"""
    return np.sum(relevance[:k]) / k

def recall_at_k(relevance: List[int], k: int) -> float:
    """Binary relevance: proportion of relevant items retrieved"""
    total_relevant = np.sum(relevance)
    if total_relevant == 0:
        return 0.0
    return np.sum(relevance[:k]) / total_relevant

def ndcg_at_k(relevance: List[int], k: int) -> float:
    """Compute NDCG@K for a single query"""
    return ndcg_score([relevance], [relevance], k=k)  # sklearn expects 2D arrays

# -----------------------------
# Evaluation wrapper
# -----------------------------
def evaluate_ranking(
    retrieved_lists: List[List[Tuple[dict, float]]],
    ground_truth: List[List[int]],
    k: int = 5
):
    """
    Evaluate multiple queries.

    retrieved_lists: list of top-K job lists per query
        Each job list: [(job_dict, score), ...]
    ground_truth: list of relevance lists (binary or graded) per query
        Each list: [1,0,0,1,...] aligned with job indices
    """
    precisions, recalls, ndcgs = [], [], []

    for retrieved_jobs, rel in zip(retrieved_lists, ground_truth):
        # Map retrieved jobs to ground-truth relevance
        idxs = [job["index"] for job, _ in retrieved_jobs]  # each job dict should have unique index
        relevance = [rel[i] for i in idxs]

        precisions.append(precision_at_k(relevance, k))
        recalls.append(recall_at_k(relevance, k))
        ndcgs.append(ndcg_at_k(relevance, k))

    return {
        "precision@{}".format(k): np.mean(precisions),
        "recall@{}".format(k): np.mean(recalls),
        "ndcg@{}".format(k): np.mean(ndcgs)
    }
