# ClaudeDock Ablation Report (fake)

- generated_at: 2026-12-23 23:56:22
- tasks per config: 60
- configurations: 10 (full + 9 ablations)

| config | pass rate | passed/total | avg elapsed ms | task input tokens | all input tokens | tool calls | tool errors | microcompact | rolling summaries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 100.0% | 60/60 | 198.83 | 318560 | 318560 | 104 | 6 | 1 | 0 |
| no_early_exec | 100.0% | 60/60 | 198.13 | 318560 | 318560 | 104 | 6 | 1 | 0 |
| serial_tools | 100.0% | 60/60 | 199.82 | 318560 | 318560 | 104 | 6 | 1 | 0 |
| no_microcompact | 100.0% | 60/60 | 204.87 | 344155 | 344201 | 104 | 6 | 0 | 1 |
| no_rolling_summary | 100.0% | 60/60 | 208.05 | 318560 | 318560 | 104 | 6 | 1 | 0 |
| no_compaction | 100.0% | 60/60 | 203.17 | 344111 | 344111 | 104 | 6 | 0 | 0 |
| no_skills | 91.67% | 55/60 | 202.43 | 285118 | 285118 | 104 | 11 | 1 | 0 |
| no_memory | 91.67% | 55/60 | 195.05 | 287031 | 287031 | 104 | 10 | 1 | 0 |
| no_subagent | 91.67% | 55/60 | 193.9 | 282278 | 282278 | 104 | 11 | 1 | 0 |
| no_mcp | 91.67% | 55/60 | 189.15 | 316256 | 316256 | 104 | 14 | 1 | 0 |

## Analysis

- latency_reduction_vs_serial_tools_pct: 0.5
- latency_reduction_vs_no_early_exec_pct: -0.35
- rolling_summary_reduction_vs_no_microcompact_pct: 100.0
- task_input_token_reduction_vs_no_compaction_pct: 7.43
- all_input_token_reduction_vs_no_compaction_pct: 7.43
- pass_rate_improvement_vs_ablation_pct: {'no_early_exec': 0.0, 'serial_tools': 0.0, 'no_microcompact': 0.0, 'no_rolling_summary': 0.0, 'no_compaction': 0.0, 'no_skills': 9.09, 'no_memory': 9.09, 'no_subagent': 9.09, 'no_mcp': 9.09}

> Note: offline fake provider dry-run. Percentages are computed from the same harness but are not a substitute for measurements with a real Claude model.
