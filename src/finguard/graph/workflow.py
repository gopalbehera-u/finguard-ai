from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from finguard.graph.nodes import make_nodes
from finguard.graph.state import GraphState
from finguard.model.generate import generate_text
from finguard.retrieval.retriever import get_retriever
from finguard.scope.scope_router import get_scope_router


def _after_scope(state: dict) -> str:
    # scope_check sets "route" only when it already produced the final reply
    return "done" if "route" in state else "retrieve"


def build_graph(router=None, retriever=None, generator=generate_text):
    router = router or get_scope_router()
    retriever = retriever or get_retriever()
    scope_check, retrieve, generate = make_nodes(router, retriever, generator)

    g = StateGraph(GraphState)
    g.add_node("scope_check", scope_check)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)

    g.add_edge(START, "scope_check")
    g.add_conditional_edges(
        "scope_check", _after_scope, {"done": END, "retrieve": "retrieve"}
    )
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


@lru_cache
def _default_graph():
    return build_graph()


def run_question(question: str, graph=None) -> dict:
    """Run one question through the graph and return the final state."""
    graph = graph or _default_graph()
    return graph.invoke({"question": question})