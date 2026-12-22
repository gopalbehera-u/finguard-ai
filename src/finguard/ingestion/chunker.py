import hashlib
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from finguard.config import get_settings
from finguard.ingestion.loader import LoadedDocument


@dataclass
class Chunk:
    """One searchable piece of a document, with its source info."""
    chunk_id: str
    text: str
    source: str
    page: int | None
    doc_hash: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)

    def to_metadata(self) -> dict:
        """Flat metadata for ChromaDB (it rejects None and nested values)."""
        meta = {
            "source": self.source,
            "doc_hash": self.doc_hash,
            "chunk_index": self.chunk_index,
        }
        if self.page is not None:
            meta["page"] = self.page
        meta.update(self.metadata)
        return meta


def make_chunk_id(doc_hash: str, page: int | None, index: int) -> str:
    raw = f"{doc_hash}:{page}:{index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def chunk_documents(
    docs: list[LoadedDocument],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    cfg = get_settings().chunking
    size = chunk_size or cfg.chunk_size
    overlap = cfg.chunk_overlap if chunk_overlap is None else chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Chunk] = []
    for doc in docs:
        first_line = doc.text.strip().split("\n")[0].strip()
        title = first_line if len(first_line) <= 80 else ""
        for i, piece in enumerate(splitter.split_text(doc.text)):
            piece = piece.strip()
            if not piece:
                continue
            if i > 0 and title:
                piece = f"{title}\n{piece}"   # keep the topic on every chunk
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(doc.doc_hash, doc.page, i),
                    text=piece,
                    source=doc.source,
                    page=doc.page,
                    doc_hash=doc.doc_hash,
                    chunk_index=i,
                    metadata=dict(doc.metadata),
                )
            )
    return chunks