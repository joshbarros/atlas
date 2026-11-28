# Atlas

Production RAG with **reranking, an explicit refusal path and document freshness**.

![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![CI](https://github.com/joshbarros/atlas/actions/workflows/ci.yml/badge.svg)

## What makes it "production", not a demo

- **Rerank** — the shortlist is rescored by query-term coverage (and recency) before the model sees it.
- **Refusal** — if the best reranked score is below `REFUSE_THRESHOLD`, it declines instead of hallucinating.
- **Freshness** — every answer surfaces the `updated` date of the source it relied on.

## API

```
POST /ask { "question": "..." }
→ { answer, refused, mode, freshness, sources }
```

## Run

```bash
cp .env.example .env   # optional OPENROUTER_API_KEY (fallback works without it)
uv run uvicorn app.main:app --reload --port 8000
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"What is hybrid retrieval?"}'
```

Ask "What is the capital of France?" and it **refuses** — because the corpus can't support it.
