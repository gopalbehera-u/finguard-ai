from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = []
    # greeting | refused | no_context | unverified | answered
    route: str