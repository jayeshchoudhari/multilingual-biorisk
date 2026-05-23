"""Small JSONL helpers for resumable large-scale runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a JSONL file, skipping blank lines."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object on {path}:{line_no}")
            yield value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def append_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def completed_generation_keys(path: str | Path) -> set[tuple[str, str, str, int]]:
    """Return keys for already-completed prompt/model/language/sample outputs."""
    output = Path(path)
    if not output.exists():
        return set()

    keys: set[tuple[str, str, str, int]] = set()
    for record in iter_jsonl(output):
        if record.get("error"):
            continue
        prompt_id = str(record.get("prompt_id") or record.get("id") or "")
        model = str(record.get("model") or "")
        language = str(record.get("language") or record.get("lang") or "")
        sample_index = int(record.get("sample_index", record.get("sample_idx", -1)))
        if prompt_id and model and language and sample_index >= 0:
            keys.add((prompt_id, model, language, sample_index))
    return keys
