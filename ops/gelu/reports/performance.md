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
