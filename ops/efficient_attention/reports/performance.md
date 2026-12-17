# 性能分册: efficient_attention（2026-12-10）

- 中央性能基线（复审 #81 三轮后）：`ops.efficient_attention.a1` 已登记
  `common/perf_registry.py`（**仅 ascend910 profile 入选**）；基线
  **0.294 ms**（干净树采集，git_commit `78d630b`），同环境独立复跑
  **0.257 ms（-12.6%）→ OK，FAIL 0 / WARN 0 / NEW 0**。
- Attention 专属对比报告：
  `probes/out/ascend910_efficient_attention_perf_compare.md`
  （公共 `probes/out/ascend910_perf_compare_gate.md` 保持 #72/#74 原
  52 条结果上下文）。
- 底层 FlagGems efficient SDPA 的算子级性能另见
  `probes/out/ascend910_attention_probe.json` 的 flaggems 项。
