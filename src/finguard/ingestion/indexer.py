import chromadb

from finguard.config import get_settings
from finguard.ingestion.chunker import Chunk
from finguard.retrieval.embeddings import embed_texts


def get_collection(chroma_path: str | None = None, name: str | None = None):
    """Open (or create) the ChromaDB collection on disk."""
    settings = get_settings()
    path = chroma_path or str(settings.path("chroma_db"))
    name = name or settings.retrieval.collection_name
    client = chromadb.PersistentClient(path=path)
    # cosine distance, so similarity = 1 - distance (matches our thresholds)
    return client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


def index_chunks(chunks: list[Chunk], collection=None) -> int:
    """Embed and store chunks. Same chunk_id is overwritten, never duplicated."""
    if not chunks:
        return 0
    collection = collection or get_collection()
    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embed_texts([c.text for c in chunks]),
        metadatas=[c.to_metadata() for c in chunks],
    )
    return len(chunks)


def remove_source(source: str, collection=None) -> None:
    """Delete every chunk that came from one file (used when a policy is retired)."""
    collection = collection or get_collection()
    collection.delete(where={"source": source})


def remove_stale_versions(source: str, current_hash: str, collection=None) -> None:
    """Delete chunks of a file whose doc_hash is not the current version."""
    collection = collection or get_collection()
    collection.delete(
        where={"$and": [{"source": source}, {"doc_hash": {"$ne": current_hash}}]}
    )