# Evaluation Results


Held-out set: 28 hand-written questions (data/eval/eval_set.json), not used in training.

| Type | Base Qwen2.5-0.5B + RAG | Fine-tuned (QLoRA) + RAG |
|---|---|---|
| answerable | 7/14 (50%) | 13/14 (93%) |
| missing product | 6/6 | 6/6 |
| off-topic | 6/6 | 6/6 |
| emergency | 2/2 | 2/2 |
| **total** | **21/28** | **27/28** |

## Findings
- Fine-tuning improved answerable questions by 43 points.
- Code guardrails kept refusal/emergency results at 100% for both models.
- Base model failures: empty "[1]" answers, wrong fact (monthly vs quarterly), false refusal.
- Known limit: calculation questions are refused by design.
- Caveat: small test set written by one person.