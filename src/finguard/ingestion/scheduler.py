import time
from datetime import datetime, timezone

from finguard.config import get_settings
from finguard.ingestion.change_detector import load_manifest

STALE_AFTER_DAYS = 90  # TODO: move to configs/settings.yaml later


def find_stale_sources(manifest: dict | None = None, max_age_days: int = STALE_AFTER_DAYS) -> list[dict]:
    """Files whose last ingestion is older than max_age_days."""
    manifest = load_manifest() if manifest is None else manifest
    now = datetime.now(timezone.utc)
    stale = []
    for name, info in manifest.items():
        ingested = datetime.fromisoformat(info["ingested_at"])
        age = (now - ingested).days
        if age > max_age_days:
            stale.append({"source": name, "age_days": age})
    return stale


def run_once() -> None:
    """One cycle: sync the index, then report stale sources."""
    from scripts.sync_index import sync

    result = sync()
    changes = len(result["new"]) + len(result["changed"]) + len(result["removed"])
    print(f"[sync] {changes} change(s), {result['total_chunks']} chunks in index")
    for item in find_stale_sources():
        print(f"[ALERT] {item['source']} not updated for {item['age_days']} days")


def run_forever(interval_minutes: int = 60) -> None:
    """Check for policy changes on a schedule. Stop with Ctrl + C."""
    print(f"Watching {get_settings().path('raw_data')} every {interval_minutes} min. Ctrl + C to stop.")
    while True:
        run_once()
        time.sleep(interval_minutes * 60)


if __name__ == "__main__":
    import sys

    run_forever(int(sys.argv[1]) if len(sys.argv) > 1 else 60)