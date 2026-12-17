# 性能分册: gelu（2026-11-25/26, 真机 卡 6）

## 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

## 结果（原始 JSON 为准）

```
{"triton_ms": 0.0749, "triton_GBps": 895.4, "native_ms": 0.0343, "native_GBps": 1955.25, "torch_ms": 0.0343, "torch_GBps": 1959.02, "reference_ms": 0.8809, "reference_GBps": 76.19, "triton_vs_native": 0.458}
{"triton_ms": 0.0764, "triton_GBps": 878.75, "native_ms": 0.035, "native_GBps": 1919.2, "torch_ms": 0.0349, "torch_GBps": 1923.57, "reference_ms": 0.8963, "reference_GBps": 74.87, "triton_vs_native": 0.458}
{"triton_ms": 0.0764, "triton_GBps": 1756.13, "native_ms": 0.0692, "native_GBps": 1940.82, "torch_ms": 0.0692, "torch_GBps": 1940.03, "reference_ms": 0.7372, "reference_GBps": 182.07, "triton_vs_native": 0.906}
```

## 判读

对照口径详见 reports/perf_*.json; 复现命令见 README。
`1.088×` 仅适用 **8192×8192 半精度**：fp16=1.102×，bf16=1.098×；
fp32 同形状为 0.993×。1×5000、128×5120 等小形状受 launch 开销主导
（约 0.147–0.149×），4096×4096 全 dtype 慢于 native（0.458–0.906×）；
这些目标形状应走 native。


## Ascend 910（2026-12-08, issue #72）

- 1024×1024 fp16: A1 0.122ms vs 原生 fused 0.019ms（约 6.3x；FlagGems 点式 kernel）。
- 口径: warmup 10 + iters 30 + `torch.npu.synchronize`（短采样; 共享卡绝对
  延迟有扰动）。
- 明细: `reports/perf_gelu_ascend910.json`（rows 含 native/reference 对照）。
- 说明: 归约族/gelu 的 A1 组合路径慢于厂商 fused kernel, 精度达标；
  后续优化方向为厂商 fused 或 FlagGems kernel 替换。
## PR #77 的 72 项矩阵口径（迁移方法，不复用结论）

PR #77 使用 4 shape × 3 dtype × 2 approximate mode × 3 implementation
组成 72 项矩阵，并为每个组合启动独立 Python 子进程，避免编译缓存、路由
环境变量和设备状态在组合之间串扰。该方法及 shape 已合入性能脚本：

```bash
python3 ops/gelu/script/bench_perf.py \
  --profile p800-kunlunxin --device cuda:0 --suite pr77 \
  --modes none,tanh --impls triton,flaggems,native \
  --json-out ops/gelu/reports/perf_gelu_p800-pr77-shapes.json
```

脚本会为每个组合独立执行 warmup 20 + iters 100，并在任一子项失败时返回
非零退出码。迁入的历史结果及原始 JSON 见
[kunlunxin-p800.md](kunlunxin-p800.md)；这些数字绑定 #77 的实现，不能替代
对 #68 当前 kernel 运行上述命令后新生成的性能证据。

## P800 当前实现 72 项实测（2026-12-17, PR #68 @ `0604326`, issue #64）

上节命令对 **PR #68 当前 `kernel/p800_kunlunxin.py`** 在 P800 OAM 真机
（逻辑 cuda:0，授权单卡）执行，退出码 0，72/72 条记录全部有效；原始
JSON: [perf_gelu_p800-pr77-shapes.json](perf_gelu_p800-pr77-shapes.json)，
证据归档: [evidence/kunlunxin-p800-2026-12-17](../evidence/kunlunxin-p800-2026-12-17/ANALYSIS.md)
（manifest 含 SHA、环境、口径、文件哈希；前置小用例 sanity：native 12/12、
triton 12/12 且 `triton_fwd_hits=4`>0、flaggems 12/12）。

| impl | 有效记录 | 几何均值延迟 | 相对 native | 快于 native 的项 |
|---|---|---|---|---|
| native（默认路由） | 24/24 | 0.0341 ms | 1.00× | — |
| 自研 Triton（opt-in） | 24/24（达计入标准：`measured_impl=triton` + `triton_fwd_hits>0`） | 0.0818 ms | **2.40×（慢）** | **0/24** |
| 已装 FlagGems 5.0.0 | 24/24 | 0.0851 ms | 2.50×（慢） | 3/24（仅 throughput/none；tanh 路径有 known-issues #13 饱和 NaN，不参与路由） |

异常范围：Triton 在 `throughput` fp16/none（3.33 ms，13.8×）与
`transformer` fp16/none（0.43 ms，12.6×）两项显著劣化（fp16 特定；同
shape/dtype 的 tanh 模式与 bf16/fp32 均在 1.3–3.1× 常规区间），方向仍为
慢于 native。历史划界数值 ≈2.54ms vs ≈9.58ms 原始记录未归档，继续仅作
历史标注；本次为当前实现的原始可复现测量。

**路由结论：维持 native 委托默认 + Triton 显式可选不变**——native 在
24/24 全部 shape×dtype×mode 组合上最快，满足复审结果导向判据（native
更快或 Triton 优势不稳定 → 保留现状即可，无硬性加速比要求）。本轮未
修改计算与路由，无需重跑正确性/小模型样例。
