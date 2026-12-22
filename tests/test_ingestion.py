import pytest
from scripts.sync_index import sync
from finguard.ingestion.chunker import chunk_documents
from finguard.ingestion.loader import LoadedDocument
from datetime import datetime, timedelta, timezone
from finguard.ingestion.scheduler import find_stale_sources
from finguard.ingestion.loader import (
    file_hash,
    load_directory,
    load_file,
)

from finguard.ingestion.chunker import Chunk
from finguard.ingestion.indexer import (
    get_collection,
    index_chunks,
    remove_source,
    remove_stale_versions,
)

from finguard.ingestion.change_detector import (
    detect_changes,
    load_manifest,
    record_ingested,
    save_manifest,
    scan_directory,
)


def test_load_text_file(tmp_path):
    f = tmp_path / "policy.txt"
    f.write_text("Savings rate is 3.0%.", encoding="utf-8")
    docs = load_file(f)
    assert len(docs) == 1
    assert docs[0].source == "policy.txt"
    assert "3.0%" in docs[0].text
    assert docs[0].doc_hash != ""


def test_empty_file_returns_nothing(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("   ", encoding="utf-8")
    assert load_file(f) == []


def test_unsupported_type_raises(tmp_path):
    f = tmp_path / "data.xyz"
    f.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        load_file(f)


def test_hash_changes_when_content_changes(tmp_path):
    f = tmp_path / "policy.txt"
    f.write_text("rate 3.0%", encoding="utf-8")
    h1 = file_hash(f)
    f.write_text("rate 3.5%", encoding="utf-8")
    assert file_hash(f) != h1


def test_load_directory_skips_unsupported(tmp_path):
    (tmp_path / "a.txt").write_text("hello bank", encoding="utf-8")
    (tmp_path / "b.xyz").write_text("ignore me", encoding="utf-8")
    docs = load_directory(tmp_path)
    assert [d.source for d in docs] == ["a.txt"]


def test_real_sample_file_loads():
    docs = load_directory()
    sources = [d.source for d in docs]
    assert "sample_savings_policy.txt" in sources




def test_scanned_pdf_uses_ocr(tmp_path):
    pytest.importorskip("rapidocr_onnxruntime")
    pytest.importorskip("pypdfium2")
    from PIL import Image, ImageDraw, ImageFont

    # Build an image-only PDF (no text layer), like a scanned page
    img = Image.new("RGB", (1400, 300), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=60)
    draw.text((40, 100), "Savings interest rate 3.5 percent", fill="black", font=font)
    pdf_path = tmp_path / "scanned.pdf"
    img.save(pdf_path, "PDF")

    docs = load_file(pdf_path)
    assert len(docs) == 1
    assert docs[0].metadata.get("ocr") is True
    assert "3.5" in docs[0].text




def _doc(text, page=None, meta=None):
    return LoadedDocument(
        text=text, source="policy.txt", page=page,
        doc_hash="abc123", metadata=meta or {},
    )


def test_short_text_is_one_chunk():
    chunks = chunk_documents([_doc("Savings rate is 3.0%.")])
    assert len(chunks) == 1
    assert chunks[0].text == "Savings rate is 3.0%."


def test_long_text_is_split_within_size_limit():
    text = " ".join(f"Sentence number {i} about savings accounts." for i in range(60))
    chunks = chunk_documents([_doc(text)], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)


def test_chunk_ids_unique_and_stable():
    text = " ".join(f"Sentence number {i} about loans." for i in range(60))
    first = chunk_documents([_doc(text)], chunk_size=200, chunk_overlap=20)
    second = chunk_documents([_doc(text)], chunk_size=200, chunk_overlap=20)
    ids = [c.chunk_id for c in first]
    assert len(ids) == len(set(ids))                  # unique
    assert ids == [c.chunk_id for c in second]        # same input -> same IDs


def test_metadata_is_carried_and_flat():
    chunks = chunk_documents([_doc("Rate is 3.5%.", page=2, meta={"ocr": True})])
    meta = chunks[0].to_metadata()
    assert meta["source"] == "policy.txt"
    assert meta["page"] == 2
    assert meta["ocr"] is True
    assert all(v is not None for v in meta.values())


def test_no_page_means_no_page_key():
    chunks = chunk_documents([_doc("Rate is 3.5%.")])
    assert "page" not in chunks[0].to_metadata()


def test_real_sample_file_chunks_keep_rates_intact():
    chunks = chunk_documents(load_directory())
    joined = " ".join(c.text for c in chunks)
    assert "3.5% per annum" in joined
    assert all(c.source for c in chunks)









def _chunk(cid, text, source="policy.txt", doc_hash="h1"):
    return Chunk(
        chunk_id=cid, text=text, source=source, page=None,
        doc_hash=doc_hash, chunk_index=0,
    )


@pytest.fixture
def temp_collection(tmp_path):
    return get_collection(chroma_path=str(tmp_path / "chroma"), name="test_col")


def test_index_stores_chunks(temp_collection):
    n = index_chunks(
        [_chunk("a", "Savings rate is 3.0%."), _chunk("b", "Home loan rate is 8.5%.")],
        collection=temp_collection,
    )
    assert n == 2
    assert temp_collection.count() == 2


def test_reindexing_same_chunk_does_not_duplicate(temp_collection):
    chunks = [_chunk("a", "Savings rate is 3.0%.")]
    index_chunks(chunks, collection=temp_collection)
    index_chunks(chunks, collection=temp_collection)
    assert temp_collection.count() == 1


def test_empty_list_indexes_nothing(temp_collection):
    assert index_chunks([], collection=temp_collection) == 0
    assert temp_collection.count() == 0


def test_remove_stale_versions_keeps_current(temp_collection):
    index_chunks(
        [
            _chunk("old", "Savings rate is 3.0%.", doc_hash="v1"),
            _chunk("new", "Savings rate is 3.5%.", doc_hash="v2"),
        ],
        collection=temp_collection,
    )
    remove_stale_versions("policy.txt", "v2", collection=temp_collection)
    assert temp_collection.count() == 1
    assert temp_collection.get(ids=["new"])["ids"] == ["new"]


def test_remove_source_deletes_only_that_file(temp_collection):
    index_chunks(
        [
            _chunk("a", "Savings rate.", source="savings.txt"),
            _chunk("b", "Loan rate.", source="loans.txt"),
        ],
        collection=temp_collection,
    )
    remove_source("savings.txt", collection=temp_collection)
    assert temp_collection.get()["ids"] == ["b"]




def test_everything_is_new_with_empty_manifest():
    report = detect_changes({"a.txt": "h1"}, {})
    assert report.new == ["a.txt"]
    assert report.has_changes


def test_same_hash_is_unchanged():
    manifest = {"a.txt": {"doc_hash": "h1", "ingested_at": "x"}}
    report = detect_changes({"a.txt": "h1"}, manifest)
    assert report.unchanged == ["a.txt"]
    assert not report.has_changes


def test_new_hash_is_changed_and_missing_file_is_removed():
    manifest = {
        "a.txt": {"doc_hash": "h1", "ingested_at": "x"},
        "b.txt": {"doc_hash": "h2", "ingested_at": "x"},
    }
    report = detect_changes({"a.txt": "h9"}, manifest)
    assert report.changed == ["a.txt"]
    assert report.removed == ["b.txt"]


def test_manifest_round_trip_and_scan(tmp_path):
    (tmp_path / "p.txt").write_text("rate 3.5%", encoding="utf-8")
    current = scan_directory(tmp_path)
    manifest = {}
    record_ingested(manifest, "p.txt", current["p.txt"])
    save_manifest(manifest, tmp_path / "m.json")
    loaded = load_manifest(tmp_path / "m.json")
    assert detect_changes(current, loaded).unchanged == ["p.txt"]




def _sync_env(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    col = get_collection(chroma_path=str(tmp_path / "chroma"), name="sync_test")
    return raw, col, tmp_path / "manifest.json"


def test_sync_adds_new_file(tmp_path):
    raw, col, manifest = _sync_env(tmp_path)
    (raw / "a.txt").write_text("Sample Policy\nRate is 3.5%.", encoding="utf-8")
    result = sync(col, raw, manifest)
    assert result["new"] == ["a.txt"]
    assert col.count() >= 1


def test_sync_twice_changes_nothing(tmp_path):
    raw, col, manifest = _sync_env(tmp_path)
    (raw / "a.txt").write_text("Sample Policy\nRate is 3.5%.", encoding="utf-8")
    sync(col, raw, manifest)
    count = col.count()
    result = sync(col, raw, manifest)
    assert result["unchanged"] == ["a.txt"]
    assert col.count() == count


def test_sync_replaces_changed_file(tmp_path):
    raw, col, manifest = _sync_env(tmp_path)
    f = raw / "a.txt"
    f.write_text("Sample Policy\nRate is 3.5%.", encoding="utf-8")
    sync(col, raw, manifest)
    f.write_text("Sample Policy\nRate is 4.0%.", encoding="utf-8")
    result = sync(col, raw, manifest)
    assert result["changed"] == ["a.txt"]
    text = " ".join(col.get()["documents"])
    assert "4.0%" in text and "3.5%" not in text


def test_sync_removes_deleted_file(tmp_path):
    raw, col, manifest = _sync_env(tmp_path)
    (raw / "a.txt").write_text("Sample Policy\nRate is 3.5%.", encoding="utf-8")
    sync(col, raw, manifest)
    (raw / "a.txt").unlink()
    result = sync(col, raw, manifest)
    assert result["removed"] == ["a.txt"]
    assert col.count() == 0



def test_old_source_is_flagged_stale():
    old = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
    manifest = {"old.txt": {"doc_hash": "h", "ingested_at": old}}
    stale = find_stale_sources(manifest, max_age_days=90)
    assert stale[0]["source"] == "old.txt"
    assert stale[0]["age_days"] >= 120


def test_recent_source_is_not_stale():
    now = datetime.now(timezone.utc).isoformat()
    manifest = {"new.txt": {"doc_hash": "h", "ingested_at": now}}
    assert find_stale_sources(manifest, max_age_days=90) == []