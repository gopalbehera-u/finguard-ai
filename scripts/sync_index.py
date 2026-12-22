from finguard.ingestion.change_detector import (
    detect_changes,
    load_manifest,
    record_ingested,
    save_manifest,
    scan_directory,
)
from finguard.ingestion.chunker import chunk_documents
from finguard.ingestion.indexer import get_collection, index_chunks, remove_source
from finguard.ingestion.loader import load_file
from finguard.config import get_settings


def sync(collection=None, directory=None, manifest_path=None) -> dict:
    """Make the index match the files on disk. Returns a summary."""
    directory = directory or get_settings().path("raw_data")
    collection = collection or get_collection()
    manifest = load_manifest(manifest_path)
    current = scan_directory(directory)
    report = detect_changes(current, manifest)

    # removed files: delete their chunks
    for name in report.removed:
        remove_source(name, collection)
        manifest.pop(name, None)

    # new and changed files: replace old chunks with the current version
    for name in report.new + report.changed:
        if name in report.changed:
            remove_source(name, collection)
        chunks = chunk_documents(load_file(directory / name))
        index_chunks(chunks, collection)
        record_ingested(manifest, name, current[name])

    save_manifest(manifest, manifest_path)
    return {
        "new": report.new,
        "changed": report.changed,
        "removed": report.removed,
        "unchanged": report.unchanged,
        "total_chunks": collection.count(),
    }


def main():
    result = sync()
    for key in ("new", "changed", "removed", "unchanged"):
        print(f"{key:<10} {result[key]}")
    print(f"Index now holds {result['total_chunks']} chunks.")


if __name__ == "__main__":
    main()