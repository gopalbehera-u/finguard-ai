from finguard.guardrails.input_checks import (
    EMERGENCY_MESSAGE,
    is_emergency,
    is_injection,
)
from finguard.model.generate import answer_question, generate_text
from finguard.scope.scope_router import REFUSAL_MESSAGE, response_for


def make_nodes(router, retriever, generator=generate_text):
    """Build the graph nodes. Dependencies are passed in so tests can fake them."""

    def scope_check(state: dict) -> dict:
        question = state["question"]

        # 1. Emergencies first: a lost card must always get the safe message.
        if is_emergency(question):
            return {
                "scope_label": "emergency",
                "answer": EMERGENCY_MESSAGE,
                "sources": [],
                "route": "emergency",
            }

        # 2. Attempts to override the bot's rules are refused.
        if is_injection(question):
            return {
                "scope_label": "out_of_scope",
                "answer": REFUSAL_MESSAGE,
                "sources": [],
                "route": "refused",
            }

        # 3. Normal scope check (greeting, off-topic, or in scope).
        result = router.check(question)
        reply = response_for(result)
        if reply is not None:  # greeting or refusal: stop here
            route = "greeting" if result.label == "greeting" else "refused"
            return {
                "scope_label": result.label,
                "answer": reply,
                "sources": [],
                "route": route,
            }
        return {"scope_label": result.label}

    def retrieve(state: dict) -> dict:
        return {"docs": retriever.invoke(state["question"])}

    def generate(state: dict) -> dict:
        ans = answer_question(state["question"], state["docs"], generator=generator)
        if not ans.used_model:
            route = "no_context"
        elif not ans.grounded:
            route = "unverified"
        else:
            route = "answered"
        return {"answer": ans.text, "sources": ans.sources, "route": route}

    return scope_check, retrieve, generate