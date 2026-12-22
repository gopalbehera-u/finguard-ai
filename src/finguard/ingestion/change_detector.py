import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from finguard.config import ROOT_DIR, get_settings
from finguard.ingestion.loader import SUPPORTED_EXTENSIONS, file_hash

MANIFEST_FILE = ROOT_DIR / "data" / "processed" / "manifest.json"


@dataclass
class ChangeReport:
    new: list[str]
    changed: list[str]
    removed: list[str]
    unchanged: list[str]

    @property
    def has_changes(self) -> bool:
        return bool(self.new or self.changed or self.removed)


def load_manifest(path: Path | None = None) -> dict:
    """Record of what is already indexed: {file name: {doc_hash, ingested_at}}."""
    path = path or MANIFEST_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(manifest: dict, path: Path | None = None) -> None:
    path = path or MANIFEST_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def scan_directory(directory: Path | None = None) -> dict[str, str]:
    """Current files on disk: {file name: hash}."""
    directory = directory or get_settings().path("raw_data")
    return {
        p.name: file_hash(p)
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    }


def detect_changes(current: dict[str, str], manifest: dict) -> ChangeReport:
    """Compare files on disk with the manifest."""
    new, changed, unchanged = [], [], []
    for name, doc_hash in current.items():
        if name not in manifest:
            new.append(name)
        elif manifest[name]["doc_hash"] != doc_hash:
            changed.append(name)
        else:
            unchanged.append(name)
    removed = [name for name in manifest if name not in current]
    return ChangeReport(new, changed, removed, unchanged)


def record_ingested(manifest: dict, source: str, doc_hash: str) -> None:
    manifest[source] = {
        "doc_hash": doc_hash,
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }