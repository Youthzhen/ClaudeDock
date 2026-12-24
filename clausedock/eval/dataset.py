"""Benchmark dataset schema and loader."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class DatasetError(ValueError):
    pass


class TaskSpec(BaseModel):
    id: str
    category: str
    category_name: str = ""
    title: str
    prompt: str
    files: dict[str, str] = Field(default_factory=dict)
    generated_files: list[dict[str, Any]] = Field(default_factory=list)
    memory: list[dict[str, Any]] = Field(default_factory=list)
    script: list[dict[str, Any]] = Field(default_factory=list)
    expectations: dict[str, Any] = Field(default_factory=dict)
    permission_rules: list[dict[str, Any]] = Field(default_factory=list)
    permission_mode: str | None = None
    use_mcp: bool = False
    subagent_reply: str = "子任务已完成。"
    max_turns: int | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


DEFAULT_DATASET = Path(__file__).resolve().parent / "datasets" / "benchmark_60.jsonl"


def load_tasks(path: str | Path | None = None, *, validate_full: bool | None = None) -> list[TaskSpec]:
    dataset_path = Path(path) if path else DEFAULT_DATASET
    if validate_full is None:
        validate_full = path is None
    if not dataset_path.is_file():
        raise DatasetError(f"dataset not found: {dataset_path}")
    tasks: list[TaskSpec] = []
    for lineno, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            tasks.append(TaskSpec.model_validate(json.loads(line)))
        except Exception as exc:
            raise DatasetError(f"invalid task at line {lineno}: {exc}") from exc
    ids = [t.id for t in tasks]
    if len(ids) != len(set(ids)):
        raise DatasetError("duplicate task ids in dataset")
    if validate_full:
        counts = Counter(t.category for t in tasks)
        if len(tasks) != 60 or len(counts) != 12 or any(v != 5 for v in counts.values()):
            raise DatasetError(
                f"benchmark must contain 12 categories x 5 tasks = 60; got {len(tasks)} tasks "
                f"across {len(counts)} categories: {dict(counts)}"
            )
    return tasks
