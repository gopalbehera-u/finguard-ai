import logging

from fastapi import APIRouter

from finguard.api.schemas import ChatRequest, ChatResponse
from finguard.graph.workflow import run_question
from finguard.guardrails.pii import redact

router = APIRouter()
logger = logging.getLogger("finguard.chat")


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    state = run_question(question)
    # Only the redacted question is ever logged.
    logger.info("question=%r route=%s", redact(question), state["route"])
    return ChatResponse(
        answer=state["answer"],
        sources=sorted(set(state.get("sources", []))),
        route=state["route"],
    )