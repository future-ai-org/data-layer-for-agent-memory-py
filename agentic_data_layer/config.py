"""Settings, read once from the environment (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("ADL_DATA_DIR", "./data")).resolve())
    aws_region: str | None = field(default_factory=lambda: os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"))
    # Any Bedrock text model (or cross-region inference profile) that supports tool use; no default on purpose.
    model_id: str = field(default_factory=lambda: os.environ.get("ADL_MODEL_ID", ""))
    embedding_model_id: str = field(default_factory=lambda: os.environ.get("ADL_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0"))
    embeddings: bool = field(default_factory=lambda: _flag("ADL_EMBEDDINGS", False))
    # When set, raw uploads go to s3://bucket/prefix/<doc_id>/<filename>; otherwise to data_dir/uploads.
    s3_bucket: str | None = field(default_factory=lambda: os.environ.get("ADL_S3_BUCKET") or None)
    s3_prefix: str = field(default_factory=lambda: os.environ.get("ADL_S3_PREFIX", "agentic-data-layer/uploads"))
    # Offline mode: a deterministic heuristic extractor instead of Bedrock. For demos and tests only.
    stub_bedrock: bool = field(default_factory=lambda: _flag("ADL_BEDROCK_STUB", False))
    max_upload_mb: int = field(default_factory=lambda: int(os.environ.get("ADL_MAX_UPLOAD_MB", "100")))
    pdf_pages_per_call: int = field(default_factory=lambda: int(os.environ.get("ADL_PDF_PAGES_PER_CALL", "8")))
    rows_per_call: int = field(default_factory=lambda: int(os.environ.get("ADL_ROWS_PER_CALL", "150")))
    chars_per_call: int = field(default_factory=lambda: int(os.environ.get("ADL_CHARS_PER_CALL", "24000")))
    max_output_tokens: int = field(default_factory=lambda: int(os.environ.get("ADL_MAX_OUTPUT_TOKENS", "16000")))
    workers: int = field(default_factory=lambda: int(os.environ.get("ADL_WORKERS", "2")))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "parts.sqlite3"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"


def _load_dotenv(path: Path = Path(".env")) -> None:
    """KEY=value lines from ./.env, without overriding variables already set."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_settings() -> Settings:
    _load_dotenv()
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    return s
