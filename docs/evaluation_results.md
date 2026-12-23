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



# Evaluation Results

Held-out set: 30 hand-written questions (data/eval/eval_set.json), not used in training.

| Type | Base model + RAG | Adapter v1 (115 examples) | Adapter v2 (154 examples) |
|---|---|---|---|
| answerable | 7/14 | 12/14 | 15/16 |
| missing product | 6/6 | 6/6 | 6/6 |
| off-topic | 6/6 | 6/6 | 6/6 |
| emergency | 2/2 | 2/2 | 2/2 |
| citations correct | n/a | 13/13 | 15/15 |

Notes:
- The base and v1 columns were measured on the original 28 questions. a15 and a16 were added for v2.
- a01 (calculation) fails by design.
- a14 now appears in training in near-identical wording, so it is no longer a fresh test.
- Small test set written by one person.