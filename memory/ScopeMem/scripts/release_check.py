#!/usr/bin/env python
from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

GENERATED_PATHS = [
    ROOT / "runs",
    ROOT / "build",
    ROOT / "dist",
    ROOT / ".pytest_cache",
    ROOT / "src" / "scopemem.egg-info",
]

GENERATED_DIR_NAMES = {"__pycache__", ".mypy_cache", ".ruff_cache", "htmlcov"}
SKIP_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".pyc", ".pyo"}

FORBIDDEN_PATTERNS = {
    "local path": re.compile(r"/data/(?:tc|tc_base|coign|coign_base)\b|/home/tc\b"),
    "local host prompt": re.compile(r"\btc@|\bspatial10000\b"),
    "local env name": re.compile(r"\btc_base\b|\bcoign_base\b"),
    "legacy import": re.compile(r"src\.scopemem"),
    "legacy class": re.compile(r"ScopeMemADD|ScopeMemSearch"),
    "legacy method": re.compile(r"add_conversation|answer_question"),
    "legacy env prefix": re.compile(r"MEMZERO", re.IGNORECASE),
}


def _iter_text_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        if path.is_dir():
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        if any(part in GENERATED_DIR_NAMES for part in path.relative_to(ROOT).parts):
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        files.append(path)
    return files


def main() -> int:
    problems: list[str] = []

    for path in GENERATED_PATHS:
        if path.exists():
            problems.append(f"generated path should not be published: {path.relative_to(ROOT)}")

    for path in ROOT.rglob("*"):
        if path.is_dir() and path.name in GENERATED_DIR_NAMES:
            problems.append(f"generated directory should not be published: {path.relative_to(ROOT)}")

    for path in _iter_text_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        relative = path.relative_to(ROOT)
        for label, pattern in FORBIDDEN_PATTERNS.items():
            if pattern.search(text):
                problems.append(f"{relative}: contains {label}")

    if problems:
        print("Release check failed:")
        for problem in problems:
            print(f"- {problem}")
        return 1

    print("Release check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
