"""Unified tool registry with schema export and Pydantic argument validation."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ValidationError

from ..models import ToolSpec
from .base import Tool

_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


class ToolNotFoundError(KeyError):
    def __init__(self, name: str):
        super().__init__(name)
        self.name = name

    def __str__(self) -> str:
        return f"Tool '{self.name}' not found. Use an available tool name."


class ToolValidationError(ValueError):
    def __init__(self, tool_name: str, message: str):
        super().__init__(f"Invalid arguments for tool '{tool_name}': {message}")
        self.tool_name = tool_name
        self.message = message


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ())) or "<root>"
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    return "; ".join(parts)


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, *, replace: bool = False) -> None:
        if not tool.name or not _NAME_RE.match(tool.name):
            raise ValueError(
                f"invalid tool name {tool.name!r}: must match {_NAME_RE.pattern}"
            )
        if tool.name in self._tools and not replace:
            raise ValueError(f"tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> Tool | None:
        return self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def require(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(name) from exc

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools)

    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def validate(self, name: str, raw_args: dict[str, Any] | None) -> tuple[Tool, BaseModel]:
        tool = self.require(name)
        raw = raw_args if raw_args is not None else {}
        if not isinstance(raw, dict):
            raise ToolValidationError(name, f"expected an object, got {type(raw).__name__}")
        try:
            args = tool.input_model.model_validate(raw)
        except ValidationError as exc:
            raise ToolValidationError(name, _format_validation_error(exc)) from exc
        return tool, args
