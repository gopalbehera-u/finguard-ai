from functools import lru_cache

from sentence_transformers import SentenceTransformer

from finguard.config import get_settings


@lru_cache
def get_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""
    return SentenceTransformer(get_settings().embedding.name)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert a list of texts into normalized vectors."""
    if not texts:
        return []
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Convert a single text into a vector."""
    return embed_texts([text])[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Similarity of two normalized vectors (higher = more similar)."""
    return float(sum(x * y for x, y in zip(a, b)))