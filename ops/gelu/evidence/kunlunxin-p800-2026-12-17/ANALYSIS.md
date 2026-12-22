# GELU P800 当前实现 72 项性能对照（2026-12-17）

> 本目录是 PR #68 当前 `kernel/p800_kunlunxin.py`（分支
> `feat/p800-dense-p0-64` @ `060432697cf6a8ff6d55f3b99a5656fba981a5f9`）的
> 实机性能证据，对应 issue #64 的最后一项实机验收
> （[验收范围调整, 2026-12-16](https://github.com/FLAG-OP/FlagOS-OP/issues/64#issuecomment-7772757817)）。
> 与 `evidence/kunlunxin-p800-2026-11-28/`（PR #77 迁入的历史交叉验证材料）
> 互不替代：本目录的数字绑定 #68 当前实现。

## 结论（路由判据，复审 12-16 口径）

- **native 24/24 全部有效**，几何均值 `0.0341 ms`；
- **自研 Triton 24/24 满足计入标准**（设备匹配 + 有限正耗时 +
  `measured_impl=triton` + `triton_fwd_hits>0`），几何均值 `0.0818 ms`
  = native 的 **2.40×**（慢），逐项对照 **0/24 快于 native**；
- **已装 FlagGems 5.0.0 24/24 有效**，几何均值 `0.0851 ms` = **2.50×**，
  仅 throughput（2048×2048）none 模式 3/24 快于 native，且其 tanh 路径
  有在册饱和值 NaN 缺陷（known-issues #13），不参与生产路由；
- **异常范围**：Triton 在 throughput fp16/none（3.33 ms, 13.8×）与
  transformer fp16/none（0.43 ms, 12.6×）两项显著劣化（fp16 特定，
  同 shape/dtype 的 tanh 模式与 bf16/fp32 均正常）——方向仍为"慢于
  native"，不改变结论；
- **路由决定：维持 native 委托默认 + Triton 显式可选（`GELU_P800_IMPL=triton`）
  不变。** 满足复审"若 native 更快或 Triton 优势不稳定 → 保留 native
  默认 + Triton 显式可选即可验收，无硬性加速比要求"；未修改计算与
  路由，无需重跑受影响正确性样例。

## 测量口径

- 命令（仓库根，复审 12-16 原文命令）：

```bash
python3 ops/gelu/script/bench_perf.py \
  --profile p800-kunlunxin --device cuda:0 --suite pr77 \
  --modes none,tanh --impls triton,flaggems,native \
  --json-out ops/gelu/reports/perf_gelu_p800-pr77-shapes.json
```

- 退出码 `0`；4 shape × 3 dtype × 2 mode × 3 impl = 72/72 记录，
  每组合独立子进程、warmup 20 + iters 100、计时区段前后 synchronize、
  seed=20261213。
- 前置小用例 sanity（同日）：native 12/12、triton 12/12
  （`triton_fwd_hits=4`>0）、flaggems 12/12，全部真实设备有限正耗时、
  JSON 可读。

## 文件

| 文件 | 说明 |
|---|---|
| `perf_gelu_p800-pr77-shapes.json` | 原始逐条记录（72 条，与 reports/ 同文件） |
| `env_snapshot.md` | `scripts/env_snapshot.py --device p800-kunlunxin` 输出 |
| `bench_pr77_rerun.log` | 运行日志（由 records JSON 逐条重建；原始数据以 JSON 为准） |
| `manifest.json` | 结构化索引（SHA、环境、口径、结论、文件哈希） |
