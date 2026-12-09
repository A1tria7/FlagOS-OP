# Matmul PR 验收清单

整体状态为 `PARTIAL`。 [总体报告](../REPORT.md)

<a id="ppu"></a>
## PPU

整合后 CPU 兼容检查通过。三层测试、统一黄金规格和 CUDA 基键路径的真机回归为 `TODO`，可从仓库根目录运行 `python3 ops/matmul/example.py thead-ppu` 检查三层。主线的引擎记录为 `C2-routing-boundary`。 [PPU 主线报告](../REPORT.md#ppu) · [PPU 测试报告](test-report.md#ppu) · [PPU 引擎记录](e2e_vllm_c2_thead-ppu-c2.json)

<a id="p800"></a>
## P800

最新分发和中央门禁采集于 2026-12-09 的干净提交
`b0f581b61aa4d0d55a224c643d80df8793911a68`。 [实测记录](final_validation_p800-kunlunxin-gems5.json)

| 检查项 | 状态 | 本轮证据或待办 |
|---|---|---|
| 三层、双哨兵和黄金 | `PASS` | Gems 5 下，Triton 直调、A1 Triton 和 Torch 组合各通过 216/216。Native 对照 207/216，9 项为空批维原生错误。 [精度分册](accuracy.md#p800) |
| 逐键分发 | `PASS` | 双键配置下 grad、no_grad、inference_mode 和 K=0 边界已实测，分别记录注册命中和 Triton launch。 [分发记录](p800-kunlunxin.md) |
| 性能 | `PASS`（中央门禁） | 冻结基线复测 10 OK / 0 WARN / 0 FAIL / 0 NEW。完整历史复验为 143 OK / 1 WARN / 0 FAIL，Native 波动的触发条件待确认。 [性能分册](performance.md#p800) |
| C2 | `PARTIAL` | 真实 Gemma3n TP=2 双跑及重复基线证据完成，24 次生成窗口模型前向命中。9 项源码哈希已复核，待维护者审阅。 [C2 原始记录](e2e_vllm_c2_p800-kunlunxin-gems5.json) |

Gems 4.2 历史完整轮保留 **4 FAIL / 4 WARN** 的原始判定及采样。原 PR 自查、
旧源码指纹及测试记录可从历史提交追溯。 [XPU 2 历史归档](performance_xpu2_v1/README.md) · [原 PR 历史提交](https://github.com/A1tria7/FlagOS-OP/blob/4df994d31962c3135a6dcb22a9fbc313761e90ac/ops/matmul/reports/pr-readiness.md)

## 公共交付与集成

| 检查项 | 状态 | 本轮证据或待办 |
|---|---|---|
| 核心交付物及平台入口 | `PASS` | 公共入口、两个 backend、三层测试、黄金规格和交付报告齐备。 [交付物清单](../REPORT.md#交付物清单) |
| 本地仓库检查 | `PASS`（已有复核） | 255 项 CPU 单测、Matmul CPU 兼容、包化导入、算子索引、环境索引和 evidence check。正式 PR 的门禁结果以 GitHub 检查为准 |
| 公共模块交接 | `TODO` | #35、#53、#58 的承接顺序及平台职责待维护者与下游作者确认。 [MERGE.md](../MERGE.md) |
