from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from app.atlas import ask

app = FastAPI(title="Atlas", version="0.1.0")


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "atlas"}


@app.post("/ask")
def ask_endpoint(req: AskRequest) -> dict:
    return ask(req.question)
