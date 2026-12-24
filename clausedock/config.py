"""Configuration helpers (environment based, no dotenv dependency)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: str | Path) -> None:
    """Load simple KEY=VALUE lines into os.environ without overriding existing values."""
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class ContextConfig:
    context_window: int = 200_000
    max_output_tokens: int = 8_192
    high_watermark: float = 0.80
    low_watermark: float = 0.55
    keep_recent_messages: int = 6
    keep_recent_tool_results: int = 3
    truncated_result_chars: int = 800

    @property
    def budget(self) -> int:
        return max(1_000, self.context_window - self.max_output_tokens)

    @property
    def high_tokens(self) -> int:
        return int(self.budget * self.high_watermark)

    @property
    def low_tokens(self) -> int:
        return int(self.budget * self.low_watermark)


@dataclass
class AgentConfig:
    """Feature switches. They double as the axes of the ablation study."""

    max_turns: int = 30
    max_tokens: int = 8_192
    temperature: float | None = None
    enable_parallel_tools: bool = True
    enable_early_exec: bool = True
    enable_microcompact: bool = True
    enable_rolling_summary: bool = True
    enable_skills: bool = True
    enable_memory: bool = True
    enable_subagents: bool = True
    enable_mcp: bool = True
    enable_task_state: bool = True
    permission_mode: str = "default"
    context: ContextConfig = field(default_factory=ContextConfig)

    def copy(self) -> "AgentConfig":
        import copy

        return copy.deepcopy(self)


@dataclass
class ProviderConfig:
    api_key: str = ""
    base_url: str = "https://api.anthropic.com"
    model: str = "claude-sonnet-4-5"
    timeout: float = 120.0
    max_retries: int = 3

    @classmethod
    def from_env(cls) -> "ProviderConfig":
        return cls(
            api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            model=os.environ.get("CLAUDEDOCK_MODEL", "claude-sonnet-4-5"),
            timeout=float(os.environ.get("CLAUDEDOCK_TIMEOUT", "120")),
        )
