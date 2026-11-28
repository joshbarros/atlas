from __future__ import annotations

import math
import os
import re
from datetime import date

import httpx

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "what", "is", "the", "of", "a", "an", "to", "and", "in", "for", "how", "does",
    "do", "why", "which", "on", "with", "that", "this", "are", "it", "be", "was",
}

# (id, source, updated, text)
DOCS = [
    (
        "rag:1",
        "rag.md",
        date(2026, 11, 20),
        "Hybrid retrieval combines BM25 lexical search for exact terms with vector similarity for paraphrases, fused with Reciprocal Rank Fusion. Rerank the shortlist with a cross-encoder.",
    ),
    (
        "rag:2",
        "rag.md",
        date(2026, 11, 20),
        "A production RAG system must refuse when retrieval confidence is low: a confident wrong answer is worse than 'I do not have enough to answer that'.",
    ),
    (
        "agents:1",
        "agents.md",
        date(2026, 11, 18),
        "Agent harnesses use typed tools, approval gates for irreversible actions, bounded loops and full execution traces so failures are replayable.",
    ),
    (
        "evals:1",
        "evals.md",
        date(2026, 10, 30),
        "An eval harness has a labeled ground-truth set and a threshold that blocks regressions. Measure groundedness and refusal precision.",
    ),
]


def _tok(text: str) -> list[str]:
    return _WORD.findall(text.lower())


_TOKS = [_tok(d[3]) for d in DOCS]
_N = len(_TOKS)
_DF: dict[str, int] = {}
for t in _TOKS:
    for w in set(t):
        _DF[w] = _DF.get(w, 0) + 1


def _bm25(query: str) -> list[tuple[float, int]]:
    q = [t for t in _tok(query) if t not in _STOP]
    if not q:
        return []
    avg = sum(len(t) for t in _TOKS) / _N
    k1, b = 1.5, 0.75
    scored = []
    for i, toks in enumerate(_TOKS):
        dl, s = len(toks), 0.0
        for term in q:
            tf = toks.count(term)
            if not tf:
                continue
            idf = math.log(1 + (_N - _DF.get(term, 0) + 0.5) / (_DF.get(term, 0) + 0.5))
            s += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avg))
        if s > 0:
            scored.append((s, i))
    return scored


def _rerank(query: str, scored: list[tuple[float, int]]) -> list[dict]:
    q = set(t for t in _tok(query) if t not in _STOP)
    out = []
    for s, i in scored:
        doc = DOCS[i]
        coverage = len(q & set(_TOKS[i])) / max(len(q), 1)
        recency = 1.0  # fresh docs (<= 60 days) get a small boost
        age = (date.today() - doc[2]).days
        recency = 1.1 if age <= 60 else 1.0
        score = s * (1 + coverage) * recency
        out.append(
            {
                "id": doc[0],
                "source": doc[1],
                "updated": doc[2].isoformat(),
                "text": doc[3],
                "score": round(score, 3),
            }
        )
    out.sort(key=lambda h: h["score"], reverse=True)
    return out


def _llm(context: str, question: str) -> str | None:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        with httpx.Client(timeout=30) as c:
            r = c.post(
                os.getenv("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
                + "/chat/completions",
                headers={
                    "authorization": f"Bearer {key}",
                    "content-type": "application/json",
                },
                json={
                    "model": os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat"),
                    "messages": [
                        {
                            "role": "system",
                            "content": "Answer only from context and cite [id]. If unsupported, refuse.",
                        },
                        {
                            "role": "user",
                            "content": f"Context:\n{context}\n\nQuestion: {question}",
                        },
                    ],
                    "temperature": 0.2,
                    "max_tokens": 350,
                },
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001
        return None


def ask(question: str) -> dict:
    threshold = float(os.getenv("REFUSE_THRESHOLD", "0.45"))
    hits = _rerank(question, _bm25(question))[:4]
    if not hits or hits[0]["score"] < threshold:
        return {
            "answer": "I don't have enough in the indexed documents to answer that.",
            "refused": True,
            "sources": [],
        }

    ctx = "\n\n".join(
        f"[{h['id']}] (updated {h['updated']})\n{h['text']}" for h in hits
    )
    answer = _llm(ctx, question)
    mode = "llm"
    if not answer:
        answer = hits[0]["text"]
        mode = "fallback"
    return {
        "answer": answer,
        "refused": False,
        "mode": mode,
        "freshness": hits[0]["updated"],
        "sources": [{"id": h["id"], "updated": h["updated"]} for h in hits],
    }
