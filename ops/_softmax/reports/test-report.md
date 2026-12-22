# 测试报告: _softmax（2026-11-25/26, 真机 卡 6）

## 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_err': 4.768e-07, 'sentinel': 'deterministic+sensitive', 'latency_ms': 61.6563, 'GBps': 557.28} |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::_softmax@AutogradCUDA', 'intercepted_calls': 4, 'public_softmax_hits_primitive_registr |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'mini-attention with aten::_softmax (bf16)', 'out_diff': 0.0, 'continuation_match': True, 'grad |
| 黄金 | CPU 权威黄金真机校验 | ✅ native: _softmax: native @ cuda:6 24 / 24 PASS, worst=6.104e-05 |

## op 层拦截证据

```
{'ok': True, 'registered': 'aten::_softmax@AutogradCUDA', 'intercepted_calls': 4, 'public_softmax_hits_primitive_registry': 1, 'inference_mode_note': 'inference_mode 命中 0'}
```

## 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）


## 平台: ascend910（issue #72, 2026-12-08）

| 层级 | 结果 |
|---|---|
| kernel | ✅ `test/kernel_level.py ascend910`（真机同步） |
| op | ✅ `test/op_level.py ascend910`（双键拦截，inference_mode 命中 1） |
| framework | ✅ `test/framework_level.py ascend910`（mini consumer 容差对拍） |
| 黄金 | ✅ 24/24 PASS, worst 3.906e-03 |
| 性能 | 1024×1024 fp16: A1 0.081ms vs 原生 0.016ms（约 5x）；明细 `perf__softmax_ascend910.json` |
| C2 | C2-routing-boundary：生成窗口 0；引擎内定向探针 rel ~3e-4 |

环境/命令/原始 JSON: [probes/ascend910_dense_p0_report.md](../../../probes/ascend910_dense_p0_report.md)。
## 平台 2: p800-kunlunxin-gems5（issue #64, 2026-11-30, 真机物理 XPU2）

> 环境: `flagos-p800-gems5-vllm0202-dev`（check_env 9/9）; profile
> `p800-kunlunxin-gems5`, `cuda:1` = 物理 XPU2。前置取证:
> probes/p800_dense_sparse_probe.py（PR for issue #65 分支）。

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | h2f 三 dtype + 多 shape + 哨兵 | ✅ max_err 9.5e-7 |
| op | 注册/拦截 + 公开 softmax 原语落点断言 + inference_mode 边界 | ✅ 拦截 4 次 + 原语落点 1 |
| framework | mini-attention aten::_softmax consumer 双跑 | ✅ out diff 0.0; 注入 6 次 |

### 黄金校验（profile p800-kunlunxin-gems5）

```
[_softmax:native@cuda:1] 24 / 24 PASS, worst=6.104e-05
```

一键三层存档: [example_p800-kunlunxin.log](example_p800-kunlunxin.log)；性能: [perf__softmax_p800-kunlunxin.json](perf__softmax_p800-kunlunxin.json)。
