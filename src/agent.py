"""A small tool-calling agent that answers policy questions with citations.

With OPENAI_API_KEY set, the LLM decides when to call the `search_policies` tool
(multi-step loop, capped at MAX_STEPS). Without a key it runs an offline,
extractive mode so the whole project is testable with no external services.
"""
import json
import os
import re

from .retriever import HybridRetriever, tokenize

MAX_STEPS = 4
SYSTEM_PROMPT = (
    "You answer questions about health plan policies. Always call search_policies "
    "before answering. Answer only from the retrieved text and cite sources as "
    "[source]. If the answer is not in the retrieved text, say you don't know."
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_policies",
        "description": "Search the policy documents and return the most relevant passages.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "source_filter": {"type": "string", "description": "Optional file name, e.g. telehealth.md"},
            },
            "required": ["query"],
        },
    },
}]


class PolicyAgent:
    def __init__(self, retriever: HybridRetriever, model: str = "gpt-4o-mini"):
        self.retriever = retriever
        self.model = model
        self.client = None
        if os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            self.client = OpenAI()

    # ---- tool -------------------------------------------------------------
    def search_policies(self, query: str, source_filter: str | None = None) -> list[dict]:
        hits = self.retriever.search(query, top_k=3, source_filter=source_filter)
        return [{"source": c.source, "chunk_id": c.chunk_id, "text": c.text} for c, _ in hits]

    # ---- entry point ------------------------------------------------------
    def answer(self, question: str) -> dict:
        if self.client:
            return self._llm_loop(question)
        return self._offline(question)

    def _llm_loop(self, question: str) -> dict:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question}]
        evidence: list[dict] = []
        for _ in range(MAX_STEPS):
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=TOOLS, temperature=0)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return self._finalize(question, msg.content or "", evidence)
            messages.append(msg)
            for call in msg.tool_calls:
                args = json.loads(call.function.arguments)
                result = self.search_policies(**args)
                evidence.extend(result)
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(result)})
        return self._finalize(question, "I could not finish within the step limit.", evidence)

    def _offline(self, question: str) -> dict:
        evidence = self.search_policies(question)
        q_terms = set(tokenize(question))
        best, best_score = "I don't know based on the available policies.", 0
        for ev in evidence:
            for sentence in re.split(r"(?<=[.!?])\s+", ev["text"]):
                score = len(q_terms & set(tokenize(sentence)))
                if score > best_score:
                    best, best_score = f"{sentence.strip()} [{ev['source']}]", score
        return self._finalize(question, best, evidence)

    # ---- guardrail --------------------------------------------------------
    @staticmethod
    def groundedness(answer: str, evidence: list[dict]) -> float:
        """Share of answer words that appear in the retrieved evidence (0-1)."""
        a = [t for t in tokenize(re.sub(r"\[.*?\]", "", answer)) if len(t) > 2]
        if not a:
            return 0.0
        ev = set(tokenize(" ".join(e["text"] for e in evidence)))
        return sum(t in ev for t in a) / len(a)

    def _finalize(self, question: str, answer: str, evidence: list[dict]) -> dict:
        score = self.groundedness(answer, evidence)
        return {
            "question": question,
            "answer": answer,
            "sources": sorted({e["source"] for e in evidence}),
            "groundedness": round(score, 2),
            "needs_review": score < 0.6,  # route low-groundedness answers to a human
        }
