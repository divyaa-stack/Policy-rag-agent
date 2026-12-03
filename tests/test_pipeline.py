from pathlib import Path

import pytest

from src.agent import PolicyAgent
from src.ingest import build_chunks, chunk_text
from src.retriever import BM25, HybridRetriever, reciprocal_rank_fusion

DATA = Path(__file__).resolve().parent.parent / "data" / "policies"


def test_chunk_overlap():
    words = " ".join(str(i) for i in range(100))
    chunks = chunk_text(words, chunk_size=40, overlap=10)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=5, overlap=5)


def test_bm25_prefers_matching_doc():
    bm = BM25(["specialty pharmacy tier four", "telehealth audio visits"])
    s = bm.scores("specialty pharmacy")
    assert s[0] > s[1]


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[0, 1, 2], [0, 2, 1]])
    assert max(fused, key=fused.get) == 0


def test_retriever_finds_right_policy():
    r = HybridRetriever(build_chunks(DATA))
    top = r.search("audio-only visits", top_k=1)[0][0]
    assert top.source == "telehealth.md"


def test_offline_agent_is_grounded_and_cited():
    agent = PolicyAgent(HybridRetriever(build_chunks(DATA)))
    agent.client = None
    out = agent.answer("How fast are expedited appeals decided?")
    assert "72 hours" in out["answer"]
    assert "claims_appeals.md" in out["answer"]
    assert out["groundedness"] >= 0.6
