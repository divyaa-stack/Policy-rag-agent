"""FastAPI service exposing the agent. Run: uvicorn src.api:app --reload"""
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from .agent import PolicyAgent
from .ingest import build_chunks
from .retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent.parent
agent = PolicyAgent(HybridRetriever(build_chunks(ROOT / "data" / "policies")))
app = FastAPI(title="Policy RAG Agent")


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Question):
    return agent.answer(q.question)
