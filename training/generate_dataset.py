"""Builds train/val/test .jsonl files from training/facts.py.

Each line = {"messages": [system, user, assistant]}, the same shape the
model sees at runtime (system prompt + numbered context + question).
"""
import json
import random
from pathlib import Path

import yaml

from training.facts import FACTS

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "synthetic"
PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))
SYSTEM = PROMPTS["system_prompt"]
REFUSAL = PROMPTS["no_context_message"]

random.seed(42)

# Questions about products that have NO document. The answer is always a refusal.
MISSING_QUESTIONS = [
    "What is the car loan interest rate?",
    "What is the personal loan interest rate?",
    "What is the education loan interest rate?",
    "What is the processing fee for a car loan?",
    "What is the current account minimum balance?",
    "What is the recurring deposit interest rate?",
    "What is the debit card annual fee?",
    "What is the NEFT transfer limit?",
    "What is the UPI daily limit?",
    "What is the cheque book fee?",
    "What are the demat account charges?",
    "What is the mutual fund exit load?",
    "What is the gold loan interest rate?",
    "What is the locker rental fee?",
    "What is the overdraft interest rate?",
    "What is the overdraft interest rate?",
    "What is the annual fee for a debit card?",
    "What is the debit card annual maintenance charge?",
    "What is the credit card joining fee?",
    "What is the home loan prepayment penalty percentage?",
    "What is the fixed deposit tax deduction rate?",
    "What is the savings account debit card fee?",

]

# Rewordings so the model does not memorize exact questions.
PREFIXES = ["", "", "Can you tell me: ", "Please tell me: ", "I want to know: "]


def format_context(passages: list[str]) -> str:
    # Same layout as retriever.format_context
    return "\n\n".join(f"[{i}] ({src})\n{text}" for i, (src, text) in enumerate(passages, 1))


def make_example(question: str, answer: str, passages: list[tuple[str, str]]) -> dict:
    user = f"Context:\n{format_context(passages)}\n\nQuestion: {question}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]
    }


def other_chunks(exclude_text: str, n: int) -> list[tuple[str, str]]:
    pool = [(f["source"], f["text"]) for f in FACTS if f["text"] != exclude_text]
    return random.sample(pool, n)


def build_answerable() -> list[dict]:
    examples = []
    for fact in FACTS:
        for question, answer in fact["qa"]:
            for _ in range(3):  # 3 variations per question
                passages = [(fact["source"], fact["text"])] + other_chunks(
                    fact["text"], random.randint(0, 3)
                )
                random.shuffle(passages)
                position = passages.index((fact["source"], fact["text"])) + 1
                q = random.choice(PREFIXES) + question
                examples.append(make_example(q, answer.format(c=position), passages))
    return examples


def build_refusals() -> list[dict]:
    examples = []
    for question in MISSING_QUESTIONS:
        for _ in range(4):
            passages = random.sample(
                [(f["source"], f["text"]) for f in FACTS], random.randint(1, 4)
            )
            examples.append(make_example(question, REFUSAL, passages))
    return examples


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    answerable, refusals = build_answerable(), build_refusals()
    print(f"Answerable: {len(answerable)} | Refusals: {len(refusals)}")

    data = answerable + refusals
    random.shuffle(data)
    n = len(data)
    train, val, test = data[: int(n * 0.8)], data[int(n * 0.8): int(n * 0.9)], data[int(n * 0.9):]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "train.jsonl", train)
    write_jsonl(OUT_DIR / "val.jsonl", val)
    write_jsonl(OUT_DIR / "test.jsonl", test)
    print(f"train {len(train)} | val {len(val)} | test {len(test)}")


if __name__ == "__main__":
    main()