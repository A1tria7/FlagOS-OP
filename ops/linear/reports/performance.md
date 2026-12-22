# 性能分册: linear（2026-11-25/26, 真机 卡 6）

## 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

## 结果（原始 JSON 为准）

```
{"M": 4096, "K": 4096, "N": 4096, "native_ms": 1.0308, "native_TFLOPS": 133.33, "torch_ms": 1.0293, "torch_TFLOPS": 133.53, "reference_ms": 4.2389, "reference_TFLOPS": 32.42, "torch_vs_native": 0.999}
{"M": 4096, "K": 4096, "N": 4096, "native_ms": 1.0302, "native_TFLOPS": 133.41, "torch_ms": 1.0272, "torch_TFLOPS": 133.8, "reference_ms": 4.2654, "reference_TFLOPS": 32.22, "torch_vs_native": 0.997}
{"M": 4096, "K": 4096, "N": 4096, "native_ms": 4.0254, "native_TFLOPS": 34.14, "torch_ms": 4.0253, "torch_TFLOPS": 34.14, "reference_ms": 4.0252, "reference_TFLOPS": 34.14, "torch_vs_native": 1.0}
```

## 判读

对照口径详见 reports/perf_*.json; 复现命令见 README。


## Ascend 910（2026-12-08, issue #72）

- fp16 1024×4096: A1 0.129ms ≈ 原生 0.127ms（逐位一致）。
- 口径: warmup 10 + iters 30 + `torch.npu.synchronize`（短采样; 共享卡绝对
  延迟有扰动）。
- 明细: `reports/perf_linear_ascend910.json`（rows 含 native/reference 对照）。
- 说明: 归约族/gelu 的 A1 组合路径慢于厂商 fused kernel, 精度达标；
  后续优化方向为厂商 fused 或 FlagGems kernel 替换。

## Biren166M（2026-12-22）

短采样（warmup 20、iters 100、前后同步；共享卡只作回归记录）：

| M×K×N | dtype | 自研后端 ms | torch 组合 ms | TFLOPS（自研） |
|---|---|---:|---:|---:|
| 4096³ | FP32 | 5.0196 | 7.0677 | 27.38 |
| 4096³ | BF16 | 2.5313 | 4.1460 | 54.30 |
| 8192³ | FP32 | 27.4371 | 40.9295 | 40.07 |
| 8192³ | BF16 | 11.6011 | 23.6048 | 94.78 |
| 4096×11008×11008 | FP32 | 48.5322 | 33.6497 | 20.45 |
| 4096×11008×11008 | BF16 | 36.9007 | 31.3977 | 26.90 |
| 1×4096×4096 | FP32 | 4.0473 | 4.1350 | 0.01 |
| 1×4096×4096 | BF16 | 2.1224 | 2.1943 | 0.02 |

`N=11008` 通过 8192 分块完成，未做 profiler 分解，不作优化收益结论。
原始数据：[perf_linear_biren.json](perf_linear_biren.json)。

## MLU590（2026-12-22，兼容性环境）

物理卡 3；短采样（warmup 20、iters 100、前后同步）：

| M×K×N | dtype | 自研后端 ms | torch 组合 ms | TFLOPS（自研） |
|---|---|---:|---:|---:|
| 4096³ | FP32 | 2.2135 | 2.1885 | 62.09 |
| 4096³ | FP16 | 0.6479 | 0.6361 | 212.13 |
| 4096³ | BF16 | 0.5438 | 0.5516 | 252.72 |
| 8192³ | FP32 | 18.5335 | 18.2903 | 59.33 |
| 8192³ | FP16 | 5.1641 | 5.0509 | 212.92 |
| 8192³ | BF16 | 5.0350 | 4.8644 | 218.38 |
| 4096×11008×11008 | FP32 | 17.2429 | 16.8950 | 57.57 |
| 4096×11008×11008 | FP16 | 4.8842 | 4.5426 | 203.24 |
| 4096×11008×11008 | BF16 | 4.6723 | 4.4946 | 212.46 |
| 1×4096×4096 | FP32 | 0.1704 | 0.0329 | 0.20 |
| 1×4096×4096 | FP16 | 0.0864 | 0.0239 | 0.39 |
| 1×4096×4096 | BF16 | 0.0858 | 0.0240 | 0.39 |

环境为兼容性镜像 `v26.04.0`（torch 2.10 / torch_mlu 1.32.2），低于
`mlu590.lock.yaml`；共享设备且未做 profiler 分解，只作回归记录。
原始数据：[perf_linear_mlu590.json](perf_linear_mlu590.json)。

锁定环境复跑命令：

```bash
python ops/linear/script/bench_perf.py --profile mlu590 \
  --json-out ops/linear/reports/perf_linear_mlu590.json
```
