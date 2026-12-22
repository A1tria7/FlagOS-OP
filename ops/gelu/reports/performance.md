# GELU 性能报告

## 平头哥 PPU（2026-11-25/26，卡 6）

### 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

### 结果（原始 JSON 为准）

```
{"triton_ms": 0.0749, "triton_GBps": 895.4, "native_ms": 0.0343, "native_GBps": 1955.25, "torch_ms": 0.0343, "torch_GBps": 1959.02, "reference_ms": 0.8809, "reference_GBps": 76.19, "triton_vs_native": 0.458}
{"triton_ms": 0.0764, "triton_GBps": 878.75, "native_ms": 0.035, "native_GBps": 1919.2, "torch_ms": 0.0349, "torch_GBps": 1923.57, "reference_ms": 0.8963, "reference_GBps": 74.87, "triton_vs_native": 0.458}
{"triton_ms": 0.0764, "triton_GBps": 1756.13, "native_ms": 0.0692, "native_GBps": 1940.82, "torch_ms": 0.0692, "torch_GBps": 1940.03, "reference_ms": 0.7372, "reference_GBps": 182.07, "triton_vs_native": 0.906}
```

### 判读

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

## 昆仑芯 P800

### 复现方法

沿用 [PR #77 的测试矩阵](kunlunxin-p800.md#pr77-history)，按 4 种形状、
3 种数据类型和 2 种近似模式组成 24 组输入。每组分别测试 native、自研
Triton 和已安装的 FlagGems。请在仓库根目录运行以下命令。

```bash
python3 ops/gelu/script/bench_perf.py \
  --profile p800-kunlunxin --device cuda:0 --suite pr77 \
  --modes none,tanh --impls triton,flaggems,native \
  --json-out /tmp/perf_gelu_p800-pr77-shapes.json
```

脚本为每条记录启动独立子进程，预热 20 次，计时 100 次，在计时区间前后
同步设备。延迟是包含调度和输出分配的前向调用均值。任一子项失败时，
脚本返回非零退出码。上述复现命令将结果写入临时目录，保留仓库中的归档。

<a id="p800-results"></a>

### 当前实现的 72 项实测（2026-12-17，PR #68，`0604326`）

在 `p800-kunlunxin-gems5` 环境的单张 P800 OAM（逻辑 `cuda:0`）上，
三条路径各通过 12 个前置小用例。正式运行退出码为 0，
[72 条原始记录](perf_gelu_p800-pr77-shapes.json)均有效。自研 Triton
每组均记录 `measured_impl=triton`，前向命中 120 次（含预热），无回退。
[归档清单](../evidence/kunlunxin-p800-2026-12-17/manifest.json)列出了
实际命令、环境版本、源码提交及文件哈希。

| 实现 | 有效记录 | 几何平均延迟 | 延迟 / native | 三种实现中延迟最低 |
|---|---:|---:|---:|---:|
| native（默认） | 24/24 | 0.0341 ms | 1.00× | 21/24 |
| 自研 Triton（显式可选） | 24/24 | 0.0818 ms | 2.40× | 0/24 |
| FlagGems 5.0.0 | 24/24 | 0.0851 ms | 2.50× | 3/24 |

**保留 native 默认路由。** native 在 24 组输入中均快于自研 Triton。
其中 FP16 的 `none` 模式差距最大，`throughput` 和 `transformer`
两组的 Triton 延迟分别为 3.33 ms 和 0.43 ms，分别是 native 的
13.8 倍和 12.6 倍。需要自研路径时可设置 `GELU_P800_IMPL=triton`。

FlagGems 仅在 `throughput`（2048×2048）的 `none` 模式下胜出，覆盖
FP16、BF16 和 FP32。其 `tanh` 路径在饱和值域可能产生 NaN，当前只作对照。
各实现的数值验证单独见[测试报告](test-report.md)。

2026-11-30 的 native 约 2.54 ms 和 Triton 约 9.58 ms 未保留原始计时记录，
仅作历史参考。旧文件 `perf_gelu_p800-kunlunxin.json` 的两行使用同一实现，
缺少命中记录。两者均未计入本次汇总。
