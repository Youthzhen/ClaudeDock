# ClaudeDock

本地 AI Coding Agent：常驻 Daemon + 多客户端（CLI / TUI）+ 可解释的 ReAct 工具循环、权限审批、上下文压缩、SubAgent、长期记忆、Skills、MCP 动态工具发现，以及一套 60 题 / 12 类的 Agent Benchmark 与 9 项消融实验。

## 特性概览

| 能力 | 实现位置 |
|---|---|
| Daemon + JSON-RPC 2.0 over TCP，多客户端共享会话、流式事件、审批转发 | `clausedock/daemon/` |
| CLI（`daemon` / `chat` / `run` / `sessions` / `tui` / `eval`）与 Textual TUI | `clausedock/cli/` |
| ReAct 流式工具循环（Anthropic SSE 解析或离线脚本回放） | `clausedock/agent/core.py`、`clausedock/llm/` |
| 统一工具注册 / Pydantic 参数校验 / 权限审批（default、acceptEdits、plan、bypassPermissions + allow/deny/ask 规则） | `clausedock/tools/` |
| Asyncio 并行调度：只读工具参数完整即提前执行（early_exec），读-写路径冲突检测，exclusive 屏障 | `clausedock/agent/scheduler.py` |
| 任务状态持久化（TaskCreate / TaskUpdate / TaskList） | `clausedock/tools/task_tools.py` |
| SubAgent 委派（`Task` 工具，独立对话与过滤后工具集） | `clausedock/agent/core.py` |
| 长期记忆（JSONL 存储、中文 bigram 分词、时间衰减召回） | `clausedock/tools/memory_tools.py` |
| Skills 渐进披露（仅注入 name/description 索引，按需加载正文） | `clausedock/tools/skill_tools.py`、`skills/` |
| MCP 客户端（stdio JSON-RPC、`tools/list` 动态发现、`notifications/tools/list_changed` 热刷新） | `clausedock/mcp/` |
| 两级上下文压缩：Microcompact 占位 + 高低水位滞回滚动摘要 | `clausedock/agent/context.py` |
| JSONL Trace 与汇总指标 | `clausedock/trace.py` |
| 60 题 Agent Benchmark、四层独立 Verifier、9 项消融 | `clausedock/eval/`、`scripts/build_benchmark.py` |

## 快速开始

```bash
# 使用已有 Conda 环境（Python 3.10+）
# 依赖：pydantic>=2.7, httpx>=0.27；可选 textual（TUI）、pytest、pytest-asyncio（测试）
python -m pytest -q

# 离线演示（无需 API Key，使用脚本化 Provider）
python -m clausedock run --provider fake --permission-mode bypassPermissions "解释 pricing.py"
python -m clausedock chat --provider fake

# 真实 Claude 模型
export ANTHROPIC_API_KEY=sk-ant-...
python -m clausedock chat --model claude-sonnet-4-5

# 常驻 Daemon + 另一终端连接
python -m clausedock daemon --port 8765
python -m clausedock chat --connect 127.0.0.1:8765
python -m clausedock sessions --connect 127.0.0.1:8765
```

安装为命令（可选）：`pip install -e .` 后可直接使用 `clausedock ...`。

环境变量见 `.env.example`。`--trace-dir ./traces` 会把每次运行写成 JSONL 轨迹文件。

## 架构

```
CLI / TUI ──JSON-RPC 2.0 (TCP)──▶ DaemonServer
                                     │  SessionRecord: Agent + MCPManager + TraceRecorder
                                     ▼
                                  Agent.run()
        ┌──────────────┬─────────────┼───────────────┬────────────────┐
        ▼              ▼             ▼               ▼                ▼
   ContextManager  ToolScheduler   Skills         MemoryStore     SubAgentRunner
   microcompact    early_exec      index/load     recall/save     Task 工具
   rolling summary 冲突检测→权限审批→ToolRegistry(内置 + 动态 MCP)
                                                      │
                                                      ▼
                                              MCPClient(stdio JSON-RPC)
```

- **工具并发**：`Tool` 声明 `read_only`、`exclusive`、`requires_approval` 与 `access_paths(args)`。流式 `ToolCallReady` 到达即校验并注册；只读工具参数完整即派发；读写涉及同一路径时写操作等待更早的读；`Bash`、`Task` 为独占屏障。
- **上下文压缩**：估算 token 超过高水位（默认 0.8）时先做 Microcompact，仅保留最近若干条 `tool_result` 原文，其余替换为占位符；若回落到低水位（0.55）以下则不再调用摘要，否则触发滚动摘要（真实模型用 LLM 摘要，离线脚本用确定性抽取摘要）。
- **权限**：规则优先级 deny > allow > ask；`deny` 在 `bypassPermissions` 下仍生效；需要审批但无审批处理器时默认拒绝；审批请求/结果写入 trace。

## Benchmark 与消融

题库：`clausedock/eval/datasets/benchmark_60.jsonl`（12 类 × 5 题：代码理解、文件定位、代码编辑、新建功能、Bug 修复、测试生成、命令执行、权限安全、技能、记忆、子代理、MCP）。四层 Verifier 独立运行：`format`（最终回答）、`tools`（工具轨迹）、`artifacts`（工作区文件）、`execution`（执行命令/测试）。全部通过且 Agent 正常结束才计为通过。

```bash
# 全量 Benchmark（离线 fake 仅验证 harness，不产生真实延迟/Token 结论）
python -m clausedock eval --provider fake --mode benchmark --output eval_results

# 10 个配置（full + 9 项消融）全量运行
python -m clausedock eval --provider fake --mode ablation --output eval_results
python -m clausedock eval --provider anthopic --mode ablation --output eval_results   # 需真实 Key

# 指定若干配置 / 限制题数 / 保存轨迹 / 保留工作区
python -m clausedock eval --mode ablation --only full,serial_tools --limit 10 --save-traces --keep-workspaces
```

消融配置：`full`、`no_early_exec`、`serial_tools`、`no_microcompact`、`no_rolling_summary`、`no_compaction`、`no_skills`、`no_memory`、`no_subagent`、`no_mcp`。报告输出到 `eval_results/benchmark_<provider>.json|md` 与 `eval_results/ablation_<provider>.json|md`，指标包括通过率、任务输入 Token、含摘要总输入 Token、工具调用/错误数、Microcompact 与滚动摘要次数、平均耗时等。

> 说明：仓库内默认的 `fake` Provider 是确定性脚本回放，用于离线验证调度、压缩、权限、MCP 与全部 Verifier；它不会调用真实模型，因此耗时、Token 与通过率结论需要设置 `ANTHROPIC_API_KEY` 后以 `--provider anthropic` 运行获得。

## 目录

```
clausedock/
  agent/        core.py, scheduler.py, context.py
  llm/          base.py, anthropic.py, fake.py
  tools/        builtin.py, registry.py, permissions.py, task_tools.py, skill_tools.py, memory_tools.py, agent_tools.py
  mcp/          client.py, manager.py, demo_server.py
  daemon/       protocol.py, server.py, client.py
  cli/          main.py, tui.py
  eval/         dataset.py, verifier.py, metrics.py, ablation.py, runner.py, cli.py, datasets/
skills/         内置技能（code-review / bug-fix / commit-message / test-generation）
scripts/        build_benchmark.py
tests/          53 项单元与集成测试
```
