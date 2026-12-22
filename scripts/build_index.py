from finguard.ingestion.chunker import chunk_documents
from finguard.ingestion.indexer import get_collection, index_chunks, remove_stale_versions
from finguard.ingestion.loader import load_directory


def main():
    docs = load_directory()
    chunks = chunk_documents(docs)
    collection = get_collection()

    # retire old versions of each file before adding the current one
    for source, doc_hash in {(d.source, d.doc_hash) for d in docs}:
        remove_stale_versions(source, doc_hash, collection)

    n = index_chunks(chunks, collection)
    print(f"Indexed {n} chunks from {len(docs)} documents.")
    print(f"Collection now holds {collection.count()} chunks.")


if __name__ == "__main__":
    main()