"""Measure retrieval quality (Recall@k) on a labelled question set."""
import json
from pathlib import Path

from .ingest import build_chunks
from .retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent.parent


def recall_at_k(retriever: HybridRetriever, eval_set: list[dict], k: int = 3) -> float:
    hits = 0
    for item in eval_set:
        sources = {c.source for c, _ in retriever.search(item["question"], top_k=k)}
        hits += item["source"] in sources
    return hits / len(eval_set)


if __name__ == "__main__":
    retriever = HybridRetriever(build_chunks(ROOT / "data" / "policies"))
    eval_set = json.loads((ROOT / "data" / "eval_set.json").read_text())
    for k in (1, 3, 5):
        print(f"Recall@{k}: {recall_at_k(retriever, eval_set, k):.2f}")
    print(f"Dense mode: {retriever.dense.kind}")
