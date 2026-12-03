# Policy RAG Agent

A tool-calling AI agent that answers health plan policy questions with **hybrid retrieval**, **citations**, and a **groundedness guardrail**. It's a clean, public rebuild of the kind of healthcare policy RAG system I work on professionally. The policy documents here are short synthetic samples, so no real member or plan data is included.

## Why it's built this way

| Problem | Approach |
|---|---|
| Policy questions mix exact terms ("Tier 4", "72 hours") with paraphrases | **Hybrid search**: BM25 (written from scratch) + dense similarity, merged with **Reciprocal Rank Fusion** |
| Sentences get cut at chunk boundaries | **Overlapping word-window chunking** with source metadata |
| LLMs can answer from memory instead of the documents | Agent must call `search_policies` first, cite `[source]`, and a **groundedness score** flags weak answers for human review |
| Hard to prove retrieval works | **Recall@k evaluation** on a labelled question set |
| Needs to run anywhere | Works **fully offline** (TF-IDF + extractive answers). Switches to an OpenAI tool-calling loop when `OPENAI_API_KEY` is set, and to real embeddings when `sentence-transformers` is installed |

## Architecture

```
question ──► PolicyAgent ──(tool call)──► search_policies
                 │                             │
                 │                 HybridRetriever: BM25 + Dense ──► RRF ──► top-k chunks
                 │                             │
                 ◄────────── evidence ─────────┘
                 │
      answer + citations ──► groundedness check ──► needs_review flag
```

## Project layout

```
src/ingest.py      load docs, overlapping chunking
src/retriever.py   BM25, dense index, RRF hybrid retriever
src/agent.py       tool-calling agent loop, offline mode, groundedness guardrail
src/evaluate.py    Recall@k evaluation
src/api.py         FastAPI service (/health, /ask)
src/cli.py         ask from the terminal
tests/             pytest unit tests
data/              sample policies + labelled eval set
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.cli "Are audio-only telehealth visits covered?"
python -m src.evaluate          # Recall@1/3/5
pytest -q                       # 6 tests
uvicorn src.api:app --reload    # then POST /ask {"question": "..."}
```

To use an LLM, set `OPENAI_API_KEY` (never commit it, `.env` is git-ignored).

## Example

```json
{
  "question": "How fast are expedited appeals decided?",
  "answer": "Expedited appeals for urgent care are decided within 72 hours. [claims_appeals.md]",
  "sources": ["claims_appeals.md", "telehealth.md"],
  "groundedness": 1.0,
  "needs_review": false
}
```

## Results (sample data)

Recall@1 = 1.00, Recall@3 = 1.00 on 8 labelled questions, and all 6 unit tests pass.

## Next steps

- Cross-encoder reranking on the fused top-k
- LLM-as-judge evaluation for answer correctness
- Larger eval set with harder, multi-document questions
