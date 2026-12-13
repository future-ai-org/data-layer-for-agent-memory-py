"""Process files from the command line, without the dashboard: adl-ingest a.pdf b.xlsx"""

from __future__ import annotations

import argparse
import logging
import mimetypes
import sys
from pathlib import Path

from .config import load_settings
from .db import Store
from .loaders import UnsupportedFile
from .pipeline import Pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--force", action="store_true", help="process again even if the same bytes were indexed before")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = load_settings()
    pipeline = Pipeline(settings, Store(settings.db_path))
    submitted: list[str] = []
    failed = False
    for path in args.files:
        try:
            sub = pipeline.submit(path.name, path.read_bytes(), mimetypes.guess_type(path.name)[0], force=args.force)
        except UnsupportedFile as e:
            print(f"{path.name}: skipped — {e}")
            failed = True
            continue
        if sub.duplicate:
            print(f"{path.name}: already indexed as {sub.document_id} (use --force to process again)")
        else:
            submitted.append(sub.document_id)
    pipeline.executor.shutdown(wait=True)  # wait for Bedrock to finish every queued file

    for doc_id in submitted:
        doc = pipeline.store.get_document(doc_id)
        line = f"{doc['filename']}: {doc['status']}, {doc['part_count']} parts (id {doc_id})"
        if doc["error"]:
            line += f" — {doc['error']}"
        failed |= doc["status"] == "failed"
        print(line)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
