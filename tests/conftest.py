from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clausedock.config import AgentConfig, ContextConfig  # noqa: E402
from clausedock.tools import PermissionManager  # noqa: E402


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


def make_permissions(workspace: Path, *, approve: bool = True, mode: str = "default"):
    async def handler(_request):
        return approve

    return PermissionManager(
        workspace=workspace,
        mode=mode,
        approval_handler=handler,
        approval_timeout=5.0,
        session_id="test",
    )


@pytest.fixture
def auto_permissions(workspace: Path) -> PermissionManager:
    return make_permissions(workspace, approve=True)


@pytest.fixture
def small_context_config() -> AgentConfig:
    return AgentConfig(
        context=ContextConfig(
            context_window=2000,
            max_output_tokens=200,
            high_watermark=0.8,
            low_watermark=0.55,
            keep_recent_messages=2,
            keep_recent_tool_results=1,
        )
    )
