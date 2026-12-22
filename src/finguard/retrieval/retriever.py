import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from finguard.config import get_settings
from finguard.ingestion.indexer import get_collection
from finguard.retrieval.embeddings import embed_query

STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "for", "to", "how", "do", "i", "my",
    "me", "are", "does", "if", "in", "on", "and", "or", "can", "will", "be",
    "this", "that", "with", "at", "it", "you", "your", "about", "tell",
}


def keyword_overlap(query: str, text: str) -> float:
    """Share of the query's meaningful words that appear in the text (0 to 1)."""
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOPWORDS]
    if not words:
        return 0.0
    text_l = text.lower()
    return sum(1 for w in words if w in text_l) / len(words)


class FinGuardRetriever(BaseRetriever):
    """Searches the approved policy index and returns cited documents."""

    collection: Any = None
    top_k: int = 4
    min_similarity: float = 0.35

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        collection = self.collection or get_collection()
        if collection.count() == 0:
            return []

        result = collection.query(
            query_embeddings=[embed_query(query)],
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"],
        )

        docs: list[Document] = []
        for text, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            semantic = 1 - dist
            keyword = keyword_overlap(query, text)
            score = 0.7 * semantic + 0.3 * keyword      # meaning + exact words
            if semantic < self.min_similarity and keyword < 0.5:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        **meta,
                        "similarity": round(score, 3),
                        "semantic": round(semantic, 3),
                        "keyword": round(keyword, 3),
                    },
                )
            )
        docs.sort(key=lambda d: d.metadata["similarity"], reverse=True)
        return docs


def get_retriever(collection=None) -> FinGuardRetriever:
    cfg = get_settings().retrieval
    return FinGuardRetriever(
        collection=collection,
        top_k=cfg.top_k,
        min_similarity=cfg.min_similarity,
    )


def format_citation(doc: Document) -> str:
    source = doc.metadata.get("source", "unknown source")
    page = doc.metadata.get("page")
    return f"{source}, page {page}" if page else source


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] ({format_citation(d)})\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )