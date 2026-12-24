"""Ablation configurations (one full system + nine single/paired removals)."""

from __future__ import annotations

from typing import Any

from ..config import AgentConfig

ABLATIONS: dict[str, dict[str, Any]] = {
    "full": {},
    "no_early_exec": {"enable_early_exec": False},
    "serial_tools": {"enable_parallel_tools": False, "enable_early_exec": False},
    "no_microcompact": {"enable_microcompact": False},
    "no_rolling_summary": {"enable_rolling_summary": False},
    "no_compaction": {"enable_microcompact": False, "enable_rolling_summary": False},
    "no_skills": {"enable_skills": False},
    "no_memory": {"enable_memory": False},
    "no_subagent": {"enable_subagents": False},
    "no_mcp": {"enable_mcp": False},
}

ABLATION_NAMES: list[str] = list(ABLATIONS)
# Nine ablations: every config except the full system.
SINGLE_ABLATIONS: list[str] = [name for name in ABLATION_NAMES if name != "full"]


def ablation_config(name: str, base: AgentConfig | None = None) -> AgentConfig:
    if name not in ABLATIONS:
        raise KeyError(f"unknown ablation config: {name}")
    cfg = (base or AgentConfig()).copy()
    for key, value in ABLATIONS[name].items():
        if not hasattr(cfg, key):
            raise AttributeError(f"unknown config field: {key}")
        setattr(cfg, key, value)
    return cfg
