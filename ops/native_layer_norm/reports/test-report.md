# 测试报告: native_layer_norm（2026-11-25/26, 真机 卡 6）

## 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_err': 0.001953125, 'sentinel': 'deterministic+sensitive', 'latency_ms': 0.0383, 'native_latency_ms': 0 |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::native_layer_norm@AutogradCUDA', 'intercepted_calls': 4, 'public_layer_norm_hits': 1,  |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'pre-LN block (LN+Linear+GELU+Linear, bf16)', 'logits_diff': 0.0, 'greedy_match': True, 'grad_m |
| 黄金 | CPU 权威黄金真机校验 | ✅ native: native_layer_norm: native @ cuda:6 24 / 24 PASS, worst=4.883e-04 |

## op 层拦截证据

```
{'ok': True, 'registered': 'aten::native_layer_norm@AutogradCUDA', 'intercepted_calls': 4, 'public_layer_norm_hits': 1, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

## 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）
- 2026-11-27 复审回归: 冻结非单位 weight、仅 input 需梯度时，PPU
  input grad 对照 CPU 误差 `7.1526e-7`。


## 平台: ascend910（issue #72, 2026-12-08）

| 层级 | 结果 |
|---|---|
| kernel | ✅ `test/kernel_level.py ascend910`（真机同步） |
| op | ✅ `test/op_level.py ascend910`（双键拦截，inference_mode 命中 1） |
| framework | ✅ `test/framework_level.py ascend910`（mini consumer 容差对拍） |
| 黄金 | ✅ 24/24 PASS, worst 2.441e-04 |
| 性能 | 1024×1024 fp16: A1 0.158ms vs 原生 0.025ms（约 6.3x）；明细 `perf_native_layer_norm_ascend910.json` |
| C2 | C2-routing-boundary：引擎生成窗口 0（公开入口被 A1 拦截走组合）；引擎内直调探针可调通 |

环境/命令/原始 JSON: [probes/ascend910_dense_p0_report.md](../../../probes/ascend910_dense_p0_report.md)。
## 平台 2: p800-kunlunxin-gems5（issue #64, 2026-11-30, 真机物理 XPU2）

> 环境: `flagos-p800-gems5-vllm0202-dev`（check_env 9/9）; profile
> `p800-kunlunxin-gems5`, `cuda:1` = 物理 XPU2。前置取证:
> probes/p800_dense_sparse_probe.py（PR for issue #65 分支）。

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 三返回值（out/mean/rstd）对拍 + 多 shape 三 dtype + bf16 双线判卷 | ✅ |
| op | 注册/拦截 + 公开 layer_norm 分解落点 + inference_mode 边界 | ✅ 拦截 4 次 + 公开 API 分解命中 1 |
| framework | pre-LN block consumer（LN+Linear+GELU+Linear）双跑 | ✅ logits/grad diff 0.0; 注入 8 次 |

### 黄金校验（profile p800-kunlunxin-gems5）

```
[native_layer_norm:native@cuda:1] 24 / 24 PASS, worst=4.883e-04
```

一键三层存档: [example_p800-kunlunxin.log](example_p800-kunlunxin.log)；性能: [perf_native_layer_norm_p800-kunlunxin.json](perf_native_layer_norm_p800-kunlunxin.json)。
