"""Ask a question from the terminal: python -m src.cli "your question" """
import json
import sys
from pathlib import Path

from .agent import PolicyAgent
from .ingest import build_chunks
from .retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Are audio-only telehealth visits covered?"
    agent = PolicyAgent(HybridRetriever(build_chunks(ROOT / "data" / "policies")))
    print(json.dumps(agent.answer(question), indent=2))
