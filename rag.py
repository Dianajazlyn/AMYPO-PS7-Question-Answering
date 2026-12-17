"""Retrieval-augmented answering with a relevance gate and mandatory citations."""
from __future__ import annotations

import re

from . import llm, store
from .config import settings

REFUSAL = "I don't have enough information in the provided documents to answer that."

SYSTEM_PROMPT = (
    "You are the AMYPO Knowledge Assistant. Answer the question using ONLY the numbered "
    "context passages provided.\n"
    "Rules:\n"
    "1. If the passages do not contain the answer, reply exactly: " + REFUSAL + "\n"
    "2. Never use outside knowledge and never guess.\n"
    "3. Be concise (1-3 sentences). Copy numbers, dates and names exactly as written.\n"
    "4. After the answer, list the passages you used like [S1] or [S1][S3]."
)

_CITE_GROUP = re.compile(r"\[\s*((?:S\d+\s*[,;]?\s*)+)\]", re.IGNORECASE)
_TRAILING_LABEL = re.compile(r"\s*(?:sources?|passages?(?: used)?)\s*:?\s*$", re.IGNORECASE)


def is_refusal(text: str) -> bool:
    t = text.lower().replace("do not", "don't")
    return "don't have enough information" in t or "not enough information" in t


def build_prompt(question: str, hits: list[dict]) -> str:
    blocks = [f"[S{i}] ({h['record_id']})\n{h['text']}" for i, h in enumerate(hits, start=1)]
    return "Context passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\n\nAnswer:"


def split_citations(text: str, n_passages: int) -> tuple[str, list[int]]:
    cited: list[int] = []
    for group in _CITE_GROUP.findall(text):
        for num in re.findall(r"S(\d+)", group, flags=re.IGNORECASE):
            idx = int(num)
            if 1 <= idx <= n_passages and idx not in cited:
                cited.append(idx)
    clean = _CITE_GROUP.sub("", text)
    clean = re.sub(r"\s+([.,;:!?])", r"\1", clean)
    clean = re.sub(r"[ \t]{2,}", " ", clean).strip()
    clean = _TRAILING_LABEL.sub("", clean).strip()
    return clean, cited


def confidence_from(similarity: float) -> float:
    """Heuristic in [0, 1]: similarity 0.20 -> 0.0, 0.70 or more -> 1.0."""
    return round(max(0.0, min(1.0, (similarity - 0.20) / 0.50)), 2)


def _refusal() -> dict:
    return {"answer": REFUSAL, "sources": [], "confidence": 0.0, "answered": False}


def answer(question: str) -> dict:
    hits = store.search(question, settings.top_k)
    relevant = [h for h in hits if h["similarity"] >= settings.min_similarity]
    if not relevant:  # relevance gate: nothing in the index is close enough, do not even call the LLM
        return _refusal()

    raw = llm.generate(SYSTEM_PROMPT, build_prompt(question, relevant))
    if is_refusal(raw):
        return _refusal()

    text, cited = split_citations(raw, len(relevant))
    used = [relevant[i - 1] for i in cited] or relevant[:1]  # fall back to the best passage
    return {
        "answer": text or raw,
        "sources": [{"record_id": h["record_id"], "snippet": h["text"][:300]} for h in used],
        "confidence": confidence_from(max(h["similarity"] for h in used)),
        "answered": True,
    }
