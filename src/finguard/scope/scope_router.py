import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from finguard.config import get_settings
from finguard.retrieval.embeddings import embed_query, embed_texts

GREETINGS = {
    "hi", "hii", "hello", "hey", "good morning", "good afternoon",
    "good evening", "thanks", "thank you", "thx", "bye", "goodbye",
    "ok", "okay",
}

# TODO: move these messages to configs/prompts.yaml later
REFUSAL_MESSAGE = (
    "I can help with banking and finance questions only, such as accounts, "
    "interest rates, loans, cards and fees. Is there something about our "
    "banking services I can help you with?"
)
GREETING_MESSAGE = (
    "Hello! I can help with banking and finance questions, such as accounts, "
    "interest rates, loans, cards and fees. What would you like to know?"
)


@dataclass
class ScopeResult:
    in_scope: bool
    label: str          # "greeting", "in_scope" or "out_of_scope"
    in_score: float     # best similarity to in-scope examples
    out_score: float    # best similarity to out-of-scope examples


def _normalize(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


class ScopeRouter:
    def __init__(self, in_examples: list[str], out_examples: list[str], threshold: float):
        self.in_vecs = np.array(embed_texts(in_examples))
        self.out_vecs = np.array(embed_texts(out_examples))
        self.threshold = threshold

    def check(self, question: str) -> ScopeResult:
        normalized = _normalize(question)
        if not normalized:
            return ScopeResult(False, "out_of_scope", 0.0, 0.0)
        if normalized in GREETINGS:
            return ScopeResult(True, "greeting", 1.0, 0.0)

        vec = np.array(embed_query(question))
        in_score = float((self.in_vecs @ vec).max())
        out_score = float((self.out_vecs @ vec).max())

        in_scope = in_score >= self.threshold and in_score > out_score
        return ScopeResult(
            in_scope=in_scope,
            label="in_scope" if in_scope else "out_of_scope",
            in_score=round(in_score, 3),
            out_score=round(out_score, 3),
        )


def load_examples(directory: Path | None = None) -> tuple[list[str], list[str]]:
    directory = directory or get_settings().path("scope_examples")
    in_examples = json.loads((directory / "in_scope.json").read_text(encoding="utf-8"))
    out_examples = json.loads((directory / "out_of_scope.json").read_text(encoding="utf-8"))
    return in_examples, out_examples


@lru_cache
def get_scope_router() -> ScopeRouter:
    in_examples, out_examples = load_examples()
    return ScopeRouter(in_examples, out_examples, get_settings().scope.threshold)


def response_for(result: ScopeResult) -> str | None:
    """Fixed reply for greetings and refusals; None means continue to retrieval."""
    if result.label == "greeting":
        return GREETING_MESSAGE
    if not result.in_scope:
        return REFUSAL_MESSAGE
    return None