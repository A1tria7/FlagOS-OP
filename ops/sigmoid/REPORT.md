# 算子总体报告：aten.sigmoid

> wt-2026-11-09-sigmoid-p800

| 项 | 值 |
|---|---|
| 算子 | `aten::sigmoid(Tensor self) -> Tensor` |
| 语义 | `1 / (1 + exp(-x))`；见 [reference.py](reference.py) |
| 路线 / 级别 | A1 / Triton |
| 设备 | `p800-kunlunxin-gems5`，算子测试使用 `cuda:1`。vLLM 最新单卡诊断使用 TP=1、`cuda:0` |
| 日期 / 状态 | 2026-12-12 实测。推理前向按 C1 交付，真实 C2 单卡基线生成超时，未验证训练梯度 |

## 实现矩阵

| 级别 | 状态 | 文件 |
|---|---|---|
| torch | 完成 | [kernel/torch_level.py](kernel/torch_level.py) |
| Triton | 实现完成；当前 P800 三层、黄金和性能复测完成 | [kernel/triton_level.py](kernel/triton_level.py) |
| 硬件级 | 未实现，本次范围外 | [kernel/hardware_level/BUILD.md](kernel/hardware_level/BUILD.md) |

## 验证矩阵

测量来自 P800 实机。发布副本已清理服务器地址、主机和个人目录标识。[脱敏记录](evidence/redaction-record.json)列出变更前后的文件摘要，测量值与原始失败状态均保留。

| 层级 | 当前状态 | 关键证据 |
|---|---|---|
| kernel | PASS | 当前提交 75 例、19 shape，max abs/rel=0，确定性与敏感性通过 |
| A1 op | PASS | 当前提交 `AutogradCUDA+CUDA` 注册；拦截 9 次，契约计数 9 次 |
| C1 应用 | PASS | 当前提交 `2×64×4096` 的 fp16/bf16/fp32 均命中且输出一致 |
| C2 vLLM | 未通过（baseline 生成超时） | TP=2/NCCL 已绕开；单卡 TP=1、`USE_FLAGGEMS=0` 在 26.33 秒完成初始化，但生成 420 秒保持 `0/2`；见[可复核材料](evidence/p800-tp1-usefg0-card3-2026-12-12/ANALYSIS.md) |
| 黄金 | PASS | 当前 Triton 93/93；最差 abs `1.192e-07`、rel `1.680e-07` |
| 性能矩阵 | 已采集 | 当前 36/36；自研 0/12 快于原生，原始 JSON 已入库 |
| dispatch | 已采集 | 直调/注册 `54.655/59.369 μs`，增量 `4.714 μs`（8.6%） |
| 中央性能入口 | 无有效回归门禁 | 历史 `NEW + 0 FAIL` 无 baseline，只表示成功入表 |

## 当前性能摘要

- 当前 FlagGems 5.0 环境中，自研 12 个组合均未超过原生。
- 最接近原生的是 `2048×2048 fp32`：自研 `0.058315 ms`、原生 `0.048688 ms`，比值 `1.198×`。
- 最差为 `64×1024 fp16` 的 `5.736×`；小/中尺寸仍受约 49～53 μs 固定启动成本影响。
- 原始 36 项 JSON 与日志见[当前验收材料](evidence/p800-current-validation-2026-11-27/ANALYSIS.md)，默认路由继续使用 native。

## 结论

当前 PR 的非 C2 硬件验收已闭环，原始日志、JSON、命令、提交与镜像摘要见[当前验收材料](evidence/p800-current-validation-2026-11-27/ANALYSIS.md)。真实 C2 已使用显式单卡 TP=1 避开原 TP=2/NCCL 错误；2026-12-12 `USE_FLAGGEMS=0` 对照也已完成 EngineCore 初始化，但首批生成在 420 秒内没有返回，故 injected 未运行、C2 不能标记为通过。分阶段材料见[单卡 baseline 对照](evidence/p800-tp1-usefg0-card3-2026-12-12/ANALYSIS.md)。性能上自研没有超过原生，默认路由保持 native。

| 交付物 | 位置 |
|---|---|
| 开发报告 | [reports/development.md](reports/development.md) |
| 测试报告 | [reports/test-report.md](reports/test-report.md) |
| 精度报告 | [reports/accuracy.md](reports/accuracy.md) |
| 性能报告 | [reports/performance.md](reports/performance.md) |
| 应用范围 | [reports/scope.md](reports/scope.md) |
