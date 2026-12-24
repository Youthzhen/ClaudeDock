from __future__ import annotations

from clausedock.agent.context import (
    ContextManager,
    ExtractiveSummarizer,
    LLMSummarizer,
)
from clausedock.config import ContextConfig
from clausedock.llm import ScriptedLLM, ScriptedTurn
from clausedock.models import (
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)
from clausedock.trace import TraceRecorder, summarize_trace


def _tool_round(tool_id: str, content: str) -> list[Message]:
    return [
        Message(
            role="assistant",
            content=[ToolUseBlock(id=tool_id, name="Read", input={"path": "a.txt"})],
        ),
        Message.from_tool_results([ToolResultBlock(tool_use_id=tool_id, content=content)]),
    ]


def _config():
    return ContextConfig(
        context_window=4000,
        max_output_tokens=200,
        high_watermark=0.8,
        low_watermark=0.55,
        keep_recent_messages=2,
        keep_recent_tool_results=1,
    )


class CountingSummarizer:
    def __init__(self, text: str = "SUMMARY"):
        self.calls = 0
        self.text = text

    async def __call__(self, messages, previous_summary):
        self.calls += 1
        return self.text, Usage(input_tokens=20, output_tokens=5)


def _history_with_big_tool_results() -> list[Message]:
    messages = [Message.user("处理三个文件")]
    for i in range(3):
        messages.extend(_tool_round(f"t{i}", chr(ord("x") + i) * 4000))
        messages.append(Message.assistant(f"文件 {i} 已读取"))
        messages.append(Message.user(f"继续 {i + 1}"))
    return messages


async def test_microcompact_below_high_watermark_is_noop():
    cfg = _config()
    cm = ContextManager(cfg, summarizer=CountingSummarizer())
    cm.append(Message.user("短对话"))
    cm.append(Message.assistant("好的"))
    events = await cm.maybe_compact()
    assert events == []
    assert cm.microcompact_count == 0 and cm.rolling_summary_count == 0


async def test_microcompact_saves_tokens_and_avoids_rolling_summary():
    cfg = _config()
    summarizer = CountingSummarizer("SHOULD_NOT_BE_USED")
    trace = TraceRecorder()
    cm = ContextManager(cfg, summarizer=summarizer, trace=trace)
    for m in _history_with_big_tool_results():
        cm.append(m)
    before = cm.estimate_tokens()
    assert before >= cfg.high_tokens, (before, cfg.high_tokens)

    events = await cm.maybe_compact()
    assert [e.kind for e in events] == ["microcompact"]
    after = cm.estimate_tokens()
    assert after <= cfg.low_tokens, (after, cfg.low_tokens)
    assert summarizer.calls == 0
    assert cm.summary is None and cm.microcompact_count == 1 and cm.rolling_summary_count == 0
    assert events[0].saved_chars > 6000

    # only the most recent tool result stays intact
    results = [b for m in cm.messages for b in m.tool_results()]
    assert results[-1].content.startswith("z")
    assert all(b.content.startswith("[microcompacted tool result") for b in results[:-1])

    summary = summarize_trace(trace.events)
    assert summary["microcompact_count"] == 1 and summary["rolling_summary_count"] == 0


async def test_without_microcompact_rolling_summary_runs_and_reduces_rolling_count():
    cfg = _config()
    full = ContextManager(cfg, summarizer=CountingSummarizer("S1"))
    no_micro = ContextManager(cfg, summarizer=CountingSummarizer("S2"), enable_microcompact=False)
    history = _history_with_big_tool_results()
    for m in history:
        full.append(m.model_copy(deep=True))
        no_micro.append(m.model_copy(deep=True))
    assert full.estimate_tokens() >= cfg.high_tokens
    await full.maybe_compact()
    await no_micro.maybe_compact()
    # with microcompact the fixed trajectory pays for zero summary calls; disabling it forces summaries
    assert full.rolling_summary_count == 0
    assert no_micro.rolling_summary_count == 1
    assert no_micro.microcompact_count == 0
    assert full.messages[0].role == "user" and no_micro.messages[0].role == "user"


async def test_rolling_summary_replaces_old_messages_and_uses_hysteresis():
    cfg = ContextConfig(
        context_window=2000,
        max_output_tokens=200,
        high_watermark=0.8,
        low_watermark=0.55,
        keep_recent_messages=2,
    )
    summarizer = CountingSummarizer("滚动摘要：用户要求修复登录 bug。")
    trace = TraceRecorder()
    cm = ContextManager(cfg, summarizer=summarizer, trace=trace)
    big = "很长的历史内容" * 250  # ~1750 tokens each
    cm.append(Message.user("历史用户消息 " + big))
    cm.append(Message.assistant("历史助手回复 " + big))
    cm.append(Message.user("当前问题：继续修复"))
    cm.append(Message.assistant("好的，先检查文件"))
    cm.append(Message.user("请继续"))
    assert cm.estimate_tokens() >= cfg.high_tokens

    events = await cm.maybe_compact()
    assert [e.kind for e in events] == ["rolling_summary"]
    assert summarizer.calls == 1
    assert cm.summary == "滚动摘要：用户要求修复登录 bug。"
    assert cm.rolling_summary_count == 1
    assert cm.messages[0].role == "user"
    assert "当前问题" in cm.messages[0].text()
    assert "历史用户消息" not in "".join(m.text() for m in cm.messages)
    assert cm.estimate_tokens() < cfg.low_tokens
    assert cm.summary_prompt().startswith("<conversation_summary>")

    usage_events = [e for e in trace.events if e["type"] == "llm_usage"]
    assert len(usage_events) == 1 and usage_events[0]["call_kind"] == "summary"
    compaction = [e for e in trace.events if e["type"] == "compaction"][-1]
    assert compaction["kind"] == "rolling_summary" and compaction["summarized_messages"] == 2

    # Hysteresis: staying below the high watermark means no second summary call.
    events2 = await cm.maybe_compact()
    assert events2 == [] and summarizer.calls == 1

    # Disabling rolling summary altogether leaves history untouched (no compaction).
    cfg_disabled = ContextConfig(context_window=2000, max_output_tokens=200)
    disabled = ContextManager(cfg_disabled, summarizer=CountingSummarizer(), enable_rolling_summary=False)
    for m in [Message.user("x" * 4000), Message.assistant("y" * 4000), Message.user("go")]:
        disabled.append(m)
    assert await disabled.maybe_compact() == []
    assert disabled.summary is None and len(disabled.messages) == 3


async def test_single_long_turn_compaction_keeps_tool_pairs_and_prepends_user():
    cfg = ContextConfig(
        context_window=2000,
        max_output_tokens=200,
        keep_recent_messages=2,
        high_watermark=0.8,
        low_watermark=0.55,
    )
    cm = ContextManager(cfg, summarizer=CountingSummarizer("单轮摘要"))
    cm.append(Message.user("一次性完成长任务"))
    big = "输出内容 " * 400
    for i in range(3):
        cm.append(
            Message(
                role="assistant",
                content=[ToolUseBlock(id=f"t{i}", name="Read", input={"path": f"{i}.py"})],
            )
        )
        cm.append(Message.from_tool_results([ToolResultBlock(tool_use_id=f"t{i}", content=big + str(i))]))
    assert cm.estimate_tokens() >= cfg.high_tokens
    events = await cm.maybe_compact()
    assert any(e.kind == "rolling_summary" for e in events)
    assert cm.messages[0].role == "user"
    assert "Conversation compacted" in cm.messages[0].text()
    # remaining tool_use / tool_result pairs stay adjacent
    uses = {b.id for m in cm.messages for b in m.tool_uses()}
    results = {b.tool_use_id for m in cm.messages for b in m.tool_results()}
    assert results <= uses


async def test_extractive_summarizer_is_deterministic():
    messages = [Message.user("实现功能 A"), Message.assistant("已完成 A，并运行 pytest")]
    summary1, usage1 = await ExtractiveSummarizer()(messages, None)
    summary2, usage2 = await ExtractiveSummarizer()(messages, "旧摘要")
    assert "实现功能 A" in summary1 and "pytest" in summary1
    assert "旧摘要" in summary2
    assert usage1.output_tokens > 0 and usage2.output_tokens > 0


async def test_llm_summarizer_uses_provider_without_tools():
    provider = ScriptedLLM(turns=[ScriptedTurn(text="LLM 生成的摘要")])
    summarizer = LLMSummarizer(provider)
    text, usage = await summarizer([Message.user("之前的对话"), Message.assistant("之前的回复")], "旧摘要")
    assert text == "LLM 生成的摘要"
    assert usage.total_tokens > 0
    request = provider.requests[0]
    assert request["tools"] == []
    assert "Previous summary" in request["messages"][0].text()
    assert "Return an updated summary" in request["messages"][0].text()
