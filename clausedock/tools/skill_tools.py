"""Skills: progressively disclosed instruction files (SKILL.md)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field

from .base import Tool, ToolContext, ToolResult


class Skill(BaseModel):
    name: str
    description: str
    body: str
    path: str = ""
    allowed_tools: list[str] = Field(default_factory=list)


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta: dict[str, str] = {}
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
        if ":" in lines[i]:
            key, value = lines[i].split(":", 1)
            meta[key.strip().lower()] = value.strip().strip('"').strip("'")
    if end is None:
        return {}, text
    return meta, "\n".join(lines[end + 1 :]).strip()


def parse_skill_file(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(text)
    name = meta.get("name") or path.parent.name
    description = meta.get("description", "")
    allowed_raw = meta.get("allowed-tools") or meta.get("allowed_tools") or ""
    allowed = [x.strip() for x in allowed_raw.split(",") if x.strip()]
    return Skill(
        name=name,
        description=description,
        body=body,
        path=str(path),
        allowed_tools=allowed,
    )


class SkillManager:
    """Discovers skills and exposes only name+description until they are loaded."""

    def __init__(self, search_paths: Iterable[str | Path]):
        self.search_paths = [Path(p) for p in search_paths]
        self._skills: dict[str, Skill] = {}
        self.loaded: list[str] = []
        self.reload()

    def reload(self) -> None:
        found: dict[str, Skill] = {}
        for base in self.search_paths:
            if not base.is_dir():
                continue
            candidates: list[Path] = []
            if (base / "SKILL.md").is_file():
                candidates.append(base / "SKILL.md")
            for child in sorted(base.iterdir()):
                if child.is_dir() and (child / "SKILL.md").is_file():
                    candidates.append(child / "SKILL.md")
            for skill_file in candidates:
                try:
                    skill = parse_skill_file(skill_file)
                except Exception:
                    continue
                found[skill.name] = skill
        self._skills = found

    def names(self) -> list[str]:
        return sorted(self._skills)

    def list_skills(self) -> list[Skill]:
        return [self._skills[n] for n in sorted(self._skills)]

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def load(self, name: str) -> Skill:
        if name not in self._skills:
            raise KeyError(name)
        if name not in self.loaded:
            self.loaded.append(name)
        return self._skills[name]

    def index_text(self) -> str:
        if not self._skills:
            return ""
        lines = ["Available skills (call the Skill tool with a skill name to load full instructions):"]
        for name in sorted(self._skills):
            s = self._skills[name]
            lines.append(f"- {name}: {s.description}")
        return "\n".join(lines)


class SkillInput(BaseModel):
    name: str = Field(description="Skill name from the available skills index")


class SkillTool(Tool):
    name = "Skill"
    description = "Load the full instructions of a named skill on demand."
    input_model = SkillInput
    read_only = True

    async def run(self, args: SkillInput, ctx: ToolContext) -> ToolResult:
        if ctx.skills is None:
            return ToolResult(content="Skills are not enabled.", is_error=True)
        try:
            skill = ctx.skills.load(args.name)
        except KeyError:
            available = ", ".join(ctx.skills.names()) or "(none)"
            return ToolResult(
                content=f"Skill '{args.name}' not found. Available: {available}",
                is_error=True,
            )
        if ctx.trace:
            ctx.trace.record(
                "skill_loaded",
                agent_id=ctx.agent_id,
                name=skill.name,
                allowed_tools=skill.allowed_tools,
            )
        meta: dict[str, Any] = {"skill": skill.name, "allowed_tools": skill.allowed_tools}
        return ToolResult(
            content=f"# Skill: {skill.name}\n\n{skill.body}",
            metadata=meta,
        )
