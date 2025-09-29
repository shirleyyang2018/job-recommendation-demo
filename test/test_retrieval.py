# test_retrieval.py

import json
import pytest
from src.retrieval import HybridJobRetriever

# Load jobs from the data file
with open("data/jobs.json", "r") as f:
    jobs = json.load(f)


def test_hybrid_retriever_init():
    retriever = HybridJobRetriever(jobs)
    assert retriever is not None
    assert hasattr(retriever, "bm25")
    assert hasattr(retriever, "embeddings")


def test_search_returns_results():
    retriever = HybridJobRetriever(jobs)
    results = retriever.search("Python Data Scientist Sydney", top_k=2)

    assert isinstance(results, list)
    assert len(results) <= 2
    for res in results:
        assert "id" in res
        assert "title" in res
        assert "hybrid_score" in res


def test_relevance_ordering():
    retriever = HybridJobRetriever(jobs)
    results = retriever.search("Python Machine Learning", top_k=3)

    # Expect "Data Scientist" to be highly ranked if present
    titles = [r["title"] for r in results]
    assert "Data Scientist" in titles[:2]


if __name__ == "__main__":
    pytest.main([__file__])
