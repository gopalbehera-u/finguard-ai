# FinGuard AI

A customer-first banking support chatbot that answers only from approved policy documents, cites its sources, and refuses to guess. Built as a portfolio project with fictional data. Not an official bank application. No live account access.

## What it does
- Answers banking questions using RAG over approved policy files, with source citations
- Uses a QLoRA fine-tuned Qwen2.5-0.5B-Instruct for tone and format (facts come from retrieval, not the model)
- Refuses off-topic questions, prompt injection attempts, and unverifiable questions
- Returns a fixed, safe message for lost cards and fraud
- Redacts card numbers, Aadhaar, PAN, phone, email, PIN and OTP before logging
- Updates automatically when policy files change, with no retraining
- Runs fully offline on a CPU laptop, or in Docker

## Architecture
Streamlit UI → FastAPI → LangGraph (emergency check → injection check → scope router → retrieval → model → output checks) → answer with citations

## Results
Held-out set of 28 hand-written questions:

| Type | Base model + RAG | Fine-tuned + RAG |
|---|---|---|
| Answerable | 7/14 | 12 to 13/14 |
| Missing product (must refuse) | 6/6 | 6/6 |
| Off-topic (must refuse) | 6/6 | 6/6 |
| Emergency | 2/2 | 2/2 |

Citation accuracy: 13/13 after citation repair.

## Run it
```bash
pip install -r requirements.txt
pip install -e .
python scripts/sync_index.py
uvicorn finguard.api.main:app
```
Or with Docker: `docker compose up`

The fine-tuned adapter is not in the repo. Train it with `training/train_qlora.py` on a free Colab GPU and place it in `models/adapters/finguard-lora/`. Without it, the base model runs.

## Tests
```bash
pytest tests/ -q
python -m evaluation.scope_eval
```

## Known limits
- Sample data only, small 0.5B model, small eval set written by one person
- Calculation questions are refused by design
- PII and injection checks are rule-based
- No authentication, and policy updates watch a local folder only

See `docs/problems_log.md` for the problems found and how each was fixed.