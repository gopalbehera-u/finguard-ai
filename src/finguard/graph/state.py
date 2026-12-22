from typing import TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict, total=False):
    question: str
    scope_label: str          # "greeting", "in_scope" or "out_of_scope"
    docs: list[Document]      # retrieved passages
    answer: str
    sources: list[str]
    # greeting | refused | no_context | unverified | answered
    route: str