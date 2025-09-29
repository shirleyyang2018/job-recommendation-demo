\# Job Recommendation System (Demo)



A modular prototype of a \*\*job recommendation pipeline\*\*, inspired by real-world challenges at SEEK.

This project demonstrates how retrieval, reranking, explainability, and evaluation can be combined into a transparent and effective recommendation system.



---



\## 🚀 Features



\- \*\*Hybrid Retrieval\*\*: Combines BM25 (keyword-based) and Semantic Embeddings for robust candidate-job matching.

\- \*\*Reranking\*\*:

  - Cross-Encoder for fine-grained query–job interaction.

  - Optional LLM reranker for personalization and human-readable rationales.

\- \*\*Explainability\*\*:

  - Show contribution of BM25 vs Semantic score.

  - Cross-encoder keyword matches.

  - LLM-generated rationale for recommendations.

\- \*\*Evaluation Metrics\*\*:

  - Precision@K

  - Recall@K

  - NDCG@K



---



\## 🏗️ System Architecture



\*\*Flow\*\*:

1\. Candidate Query / Profile

2\. Hybrid Retrieval (BM25 + Semantic Search)

3\. Top-K Jobs selected

4\. Cross-Encoder Rerank

5\. (Optional) LLM Rerank

6\. Final Recommendations + Explainability

7\. Evaluation with ranking metrics



---





