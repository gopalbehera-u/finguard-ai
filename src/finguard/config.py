from pathlib import Path
from functools import lru_cache

import yaml
from pydantic import BaseModel

# Project root = three levels up from this file (src/finguard/config.py)
ROOT_DIR = Path(__file__).resolve().parents[2]
SETTINGS_FILE = ROOT_DIR / "configs" / "settings.yaml"


class ModelConfig(BaseModel):
    name: str
    adapter_path: str
    max_new_tokens: int = 300
    temperature: float = 0.2


class EmbeddingConfig(BaseModel):
    name: str


class RetrievalConfig(BaseModel):
    top_k: int = 4
    min_similarity: float = 0.35
    collection_name: str = "finguard_policies"


class ScopeConfig(BaseModel):
    threshold: float = 0.40


class PathsConfig(BaseModel):
    raw_data: str
    processed_data: str
    chroma_db: str
    scope_examples: str


class ChunkingConfig(BaseModel):
    chunk_size: int = 800
    chunk_overlap: int = 100


class Settings(BaseModel):
    model: ModelConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    scope: ScopeConfig
    paths: PathsConfig
    chunking: ChunkingConfig

    def path(self, key: str) -> Path:
        """Return an absolute path for a key under `paths`."""
        return ROOT_DIR / getattr(self.paths, key)


@lru_cache
def get_settings() -> Settings:
    with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Settings(**data)