"""Aggregation and ablation comparison helpers for benchmark results."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable


def _round(value: float | None, digits: int = 2) -> float | None:
    if value is None:
        return None
    return round(value, digits)


def aggregate_results(results: Iterable[Any]) -> dict[str, Any]:
    results = list(results)
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    categories: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "passed": 0})
    for r in results:
        categories[r.category]["total"] += 1
        if r.passed:
            categories[r.category]["passed"] += 1
    for info in categories.values():
        info["pass_rate"] = _round(info["passed"] / info["total"] * 100, 2) if info["total"] else 0.0

    def _sum(key: str) -> int:
        return sum(int(r.metrics.get(key, 0) or 0) for r in results)

    def _avg(key: str) -> float:
        if not total:
            return 0.0
        return sum(float(r.metrics.get(key, 0) or 0) for r in results) / total

    elapsed = [r.elapsed_ms for r in results]
    aggregate = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": _round(passed / total * 100, 2) if total else 0.0,
        "total_task_input_tokens": _sum("task_input_tokens"),
        "total_all_input_tokens": _sum("all_input_tokens"),
        "total_output_tokens": _sum("output_tokens"),
        "avg_task_input_tokens": round(_avg("task_input_tokens"), 2),
        "total_tool_calls": _sum("tool_calls"),
        "total_tool_errors": _sum("tool_errors"),
        "total_permission_denials": _sum("permission_denials"),
        "total_microcompact_count": _sum("microcompact_count"),
        "total_rolling_summary_count": _sum("rolling_summary_count"),
        "total_subagent_calls": _sum("subagent_calls"),
        "avg_turns": round(_avg("turns"), 2),
        "avg_elapsed_ms": round(sum(elapsed) / len(elapsed), 2) if elapsed else 0.0,
        "total_elapsed_ms": sum(elapsed),
    }
    aggregate["categories"] = dict(sorted(categories.items()))
    return aggregate


def compute_ablation_analysis(aggregates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare ablations against the full configuration.

    Positive percentages mean the full system reduced the quantity relative to
    the ablated configuration.
    """
    analysis: dict[str, Any] = {}
    full = aggregates.get("full")

    def _pct_reduction(base: float, reduced: float) -> float | None:
        if not base:
            return None
        return round((base - reduced) / base * 100, 2)

    if full:
        serial = aggregates.get("serial_tools")
        if serial and serial.get("avg_elapsed_ms"):
            analysis["latency_reduction_vs_serial_tools_pct"] = _pct_reduction(
                float(serial["avg_elapsed_ms"]), float(full["avg_elapsed_ms"])
            )
        no_early = aggregates.get("no_early_exec")
        if no_early and no_early.get("avg_elapsed_ms"):
            analysis["latency_reduction_vs_no_early_exec_pct"] = _pct_reduction(
                float(no_early["avg_elapsed_ms"]), float(full["avg_elapsed_ms"])
            )
        no_micro = aggregates.get("no_microcompact")
        if no_micro and no_micro.get("total_rolling_summary_count", 0) > 0:
            analysis["rolling_summary_reduction_vs_no_microcompact_pct"] = _pct_reduction(
                float(no_micro["total_rolling_summary_count"]),
                float(full.get("total_rolling_summary_count", 0)),
            )
        no_compaction = aggregates.get("no_compaction")
        if no_compaction:
            if no_compaction.get("total_task_input_tokens", 0) > 0:
                analysis["task_input_token_reduction_vs_no_compaction_pct"] = _pct_reduction(
                    float(no_compaction["total_task_input_tokens"]),
                    float(full.get("total_task_input_tokens", 0)),
                )
            if no_compaction.get("total_all_input_tokens", 0) > 0:
                analysis["all_input_token_reduction_vs_no_compaction_pct"] = _pct_reduction(
                    float(no_compaction["total_all_input_tokens"]),
                    float(full.get("total_all_input_tokens", 0)),
                )
        for name, agg in aggregates.items():
            if name == "full":
                continue
            ablated = float(agg.get("pass_rate", 0.0))
            if ablated > 0:
                # relative improvement of the full system over the ablated config
                analysis.setdefault("pass_rate_improvement_vs_ablation_pct", {})[name] = round(
                    (float(full.get("pass_rate", 0.0)) - ablated) / ablated * 100, 2
                )
            else:
                analysis.setdefault("pass_rate_improvement_vs_ablation_pct", {})[name] = None
    return analysis
