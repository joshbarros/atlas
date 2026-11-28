# Architecture — Atlas

Production RAG where the boring guarantees matter: reranking, a refusal path and document freshness.

## Diagram

```mermaid
flowchart LR
  Q[question] --> B[BM25]
  B --> R["rerank: coverage + recency"]
  R --> G{"gate: score >= 0.45?"}
  G -- no --> X["refuse: not enough context"]
  G -- yes --> L["deepseek (or fallback)"]
  L --> A["answer + freshness date"]
```

## Components

| Component | Responsibility |
|-----------|----------------|
| Retriever | BM25 over a small doc set |
| Reranker | Boost query-term coverage + recent docs |
| Refusal gate | Declines below a confidence threshold |
| Answerer | Grounded answer, surfaces the source `updated` date |

## Key decisions

- **A confident wrong answer is the worst outcome** — so it refuses instead of guessing.
- **Freshness is part of the answer** — stale sources get flagged, not silently used.
- **Stopwords are filtered** — otherwise "the/of/is" create false retrieval and phantom confidence.
