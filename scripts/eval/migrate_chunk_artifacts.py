"""One-shot migration: legacy chunks.json → canonical V2 envelope.

Rewrites legacy multi-doc dict and bare-list chunks artifacts to the
canonical envelope ``{"schema_version": "1", "chunks": [...]}`` that the
post-canonicalization file readers accept. Per-chunk content is preserved
byte-faithfully — only the root shape changes.

Usage:
    uv run python scripts/eval/migrate_chunk_artifacts.py <path> [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def migrate_chunks_file(path: Path) -> None:
    """Rewrite a legacy chunks.json in place into V2 envelope shape.

    Already-V2 files are detected (top-level dict has ``chunks`` key) and
    left untouched. Legacy files are backed up to ``<name>.legacy-bak``
    before rewriting so the migration is reversible.
    """
    p = Path(path)
    original_text = p.read_text(encoding="utf-8")
    raw = json.loads(original_text)
    if isinstance(raw, dict) and "chunks" in raw:
        return
    chunks = _flatten_legacy(raw)
    backup = p.parent / (p.name + ".legacy-bak")
    backup.write_text(original_text, encoding="utf-8")
    envelope: dict[str, Any] = {"schema_version": "1", "chunks": chunks}
    p.write_text(json.dumps(envelope, indent=2), encoding="utf-8")


def migrate_path(path: Path, *, dry_run: bool = False) -> list[Path]:
    """Migrate a single chunks.json file or every chunks.json under a directory.

    Args:
        path: File or directory.
        dry_run: When True, returns the list of files that would be
            migrated without writing anything.

    Returns:
        The list of files that were (or would be) migrated. Already-V2
        files are excluded from the list.
    """
    p = Path(path)
    candidates: list[Path] = []
    if p.is_dir():
        candidates = sorted(p.rglob("chunks.json"))
    elif p.is_file():
        candidates = [p]

    migrated: list[Path] = []
    for candidate in candidates:
        if _is_already_v2(candidate):
            continue
        migrated.append(candidate)
        if not dry_run:
            migrate_chunks_file(candidate)
    return migrated


def _is_already_v2(path: Path) -> bool:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return isinstance(raw, dict) and "chunks" in raw


def _flatten_legacy(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return list(raw)
    if isinstance(raw, dict) and "chunks" not in raw:
        flat: list[dict[str, Any]] = []
        for v in raw.values():
            if not isinstance(v, list):
                raise ValueError(
                    f"multi-doc chunks dict expects list values, got {type(v).__name__}"
                )
            flat.extend(v)
        return flat
    raise ValueError(f"unsupported chunks shape: {type(raw).__name__}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="chunks.json file or directory to walk.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print files that would be migrated; write nothing.",
    )
    args = parser.parse_args(argv)

    migrated = migrate_path(args.path, dry_run=args.dry_run)
    label = "would migrate" if args.dry_run else "migrated"
    for p in migrated:
        print(f"{label}: {p}")
    print(f"{label}: {len(migrated)} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
