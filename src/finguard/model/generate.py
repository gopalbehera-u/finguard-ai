from dataclasses import dataclass, field
from functools import lru_cache
import torch
import yaml
from langchain_core.documents import Document

from finguard.config import ROOT_DIR, get_settings
from finguard.guardrails.output_checks import covers_topic, is_grounded
from finguard.model.loader import load_model
from finguard.retrieval.retriever import format_citation, format_context
from finguard.guardrails.output_checks import (
     cited_passages_match_product,
    covers_topic,
    currency_grounded,
    is_grounded,
    repair_citations,
)
@lru_cache
def get_prompts() -> dict:
    path = ROOT_DIR / "configs" / "prompts.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


import re


def has_content(text: str) -> bool:
    """False for empty answers or answers that are only a citation like '[1]'."""
    stripped = re.sub(r"\[\d+\]", "", text).strip(" .\n")
    return len(stripped) >= 5

@dataclass
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    used_model: bool = True
    grounded: bool = True


def build_messages(question: str, docs: list[Document]) -> list[dict]:
    prompts = get_prompts()
    user = f"Context:\n{format_context(docs)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": prompts["system_prompt"]},
        {"role": "user", "content": user},
    ]


def generate_text(messages: list[dict]) -> str:
    cfg = get_settings().model
    tokenizer, model = load_model()
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=cfg.temperature > 0,
            temperature=cfg.temperature if cfg.temperature > 0 else None,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def answer_question(question: str, docs: list[Document], generator=generate_text) -> Answer:
    """No context, wrong topic, or invented numbers all become 'cannot verify'."""
    fallback = get_prompts()["no_context_message"]
    if not docs or not covers_topic(question, docs):
        return Answer(text=fallback, used_model=False)

    text = generator(build_messages(question, docs))
    if not has_content(text) or not is_grounded(text, docs) or not currency_grounded(text, docs):
        return Answer(text=fallback, used_model=True, grounded=False)

    text = repair_citations(text, docs)
    if not cited_passages_match_product(question, text, docs):
        return Answer(text=fallback, used_model=True, grounded=False)

    return Answer(text=text, sources=[format_citation(d) for d in docs])
