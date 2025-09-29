from typing import List, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from openai import OpenAI

# -----------------------------
# Cross-Encoder Reranker
# -----------------------------
class CrossEncoderReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", device=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def rerank(self, query: str, retrieved_jobs: List[Tuple[dict, float]]) -> List[Tuple[dict, float]]:
        inputs = [(query, job["description"]) for job, _ in retrieved_jobs]
        encodings = self.tokenizer.batch_encode_plus(
            inputs, padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encodings)
            scores = outputs.logits.squeeze().cpu().numpy()

        reranked = sorted(
            zip([job for job, _ in retrieved_jobs], scores),
            key=lambda x: x[1],
            reverse=True
        )
        return reranked

    def explain(self, query: str, job: dict) -> str:
        # Simple keyword matching explainability
        keywords = [kw for kw in job["description"].split() if kw.lower() in query.lower()]
        return f"Matched keywords: {keywords}, Job title: {job['title']}"

# -----------------------------
# LLM Reranker (Advanced)
# -----------------------------
class LLMReranker:
    def __init__(self, model_name="gpt-4o-mini"):
        self.client = OpenAI(model=model_name)

    def rerank(self, query: str, candidate_profile: dict, retrieved_jobs: List[Tuple[dict, float]]) -> List[Tuple[dict, float]]:
        job_text = "\n".join([f"{i+1}. {job['title']}: {job['description']}"
                              for i, (job, _) in enumerate(retrieved_jobs)])
        prompt = f"""
Candidate profile: {candidate_profile}
Query: {query}
Jobs:
{job_text}

Rerank these jobs in order of relevance for this candidate and return only the job numbers in a comma-separated list.
Also provide a brief rationale for the top 3 jobs.
"""
        response = self.client.chat_completion(messages=[{"role": "user", "content": prompt}])
        order = [int(x.strip())-1 for x in response.choices[0].message.content.split(",")[0:len(retrieved_jobs)]]
        return [retrieved_jobs[i] for i in order]

    def explain(self, query: str, candidate_profile: dict, job: dict) -> str:
        return f"Candidate skills: {candidate_profile['skills']}, Job title: {job['title']}, Job skills: {job.get('skills', [])}"
