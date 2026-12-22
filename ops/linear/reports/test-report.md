# 测试报告: linear（2026-11-25/26, 真机 卡 6）

## 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_rel_err': 0.007812, 'sentinel': 'deterministic+sensitive', 'latency_ms': 1.0295, 'native_latency_ms':  |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::linear@AutogradCUDA', 'intercepted_calls': 6, 'inference_mode_note': 'inference_mode 命 |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'mini FFN (Linear+GELU+Linear, bf16)', 'logits_diff': 0.0, 'top1_match': True, 'greedy_match':  |
| 黄金 | CPU 权威黄金真机校验 | ✅ native: [linear:native@cuda:6] 146/146 PASS, worst_rel=7.752e-03 |

## op 层拦截证据

```
{'ok': True, 'registered': 'aten::linear@AutogradCUDA', 'intercepted_calls': 6, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

## 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）
- 2026-11-27 复审回归: PPU `(2,4) @ weight(4,)` 对照 CPU autograd，
  输入/权重梯度最大误差 `2.9802e-8`。


## 平台: ascend910（issue #72, 2026-12-08）

| 层级 | 结果 |
|---|---|
| kernel | ✅ `test/kernel_level.py ascend910`（真机同步） |
| op | ✅ `test/op_level.py ascend910`（双键拦截，inference_mode 命中 1） |
| framework | ✅ `test/framework_level.py ascend910`（mini consumer 容差对拍） |
| 黄金 | ✅ 146/146 PASS, worst_rel 7.812e-03 |
| 性能 | fp16 1024×4096: A1 0.129ms ≈ 原生 0.127ms（逐位一致）；明细 `perf_linear_ascend910.json` |
| C2 | C2：SmolLM2 生成命中 2057 / GPT-2 153 |

环境/命令/原始 JSON: [probes/ascend910_dense_p0_report.md](../../../probes/ascend910_dense_p0_report.md)。

## MLU590 / Biren166M CPU 兼容回归（2026-12-22）

新增 `tests/unit/test_linear_mlu_biren_cpu.py`，覆盖：

- 2D、3D、1D 输入、有/无 bias；
- 一维权重、非连续输入、零 K、零行和零输出特征；
- Biren 反向组合与 CPU autograd 对照；
- 从 `AutogradPrivateUse1`、`PrivateUse1` 两个入口注册时均安装双键；
- 原有 thead、P800、Ascend 路径选择保持不变。

结果：新增用例 28 passed；相关回归合集 173 passed / 7 skipped。
上述是 CPU 语义和分派回归，不代替 MLU/Biren 真机三层测试。

### Biren166M 真机三层（2026-12-22）

| 层 | 结果 |
|---|---|
| kernel | PASS；最大相对误差 `8.065e-3`，确定性和输入敏感哨兵通过 |
| op | PASS；注册命中 7 次，`F.linear` 命中，`inference_mode` 命中 1 次 |
| framework | PASS；mini FFN 输出、续写和梯度相对误差均为 0，linear 命中 16 次 |

真机黄金 `97/97`，性能 JSON 8 条全部完成。原始日志见
[biren_evidence/](biren_evidence/)。

### MLU590 真机三层（2026-12-22，兼容性环境）

| 层 | 结果 |
|---|---|
| kernel | PASS；最大相对误差 `7.812e-3`，确定性/输入敏感哨兵通过 |
| op | PASS；拦截 8 次，`F.linear` 命中，`inference_mode` 命中 1 次 |
| framework | PASS；mini FFN 输出、续写和梯度相对误差均为 0，linear 命中 16 次 |

真机黄金 `146/146`，性能 JSON 12 条全部完成。原始日志见
[mlu590_evidence/](mlu590_evidence/)。当前镜像低于锁定环境，因此保持
C1 兼容性结论。

真机复跑入口：

```bash
python ops/linear/example.py mlu590
python ops/linear/example.py biren
```
## 平台 2: p800-kunlunxin-gems5（issue #64, 2026-11-30, 真机物理 XPU2）

> 环境: `flagos-p800-gems5-vllm0202-dev`（check_env 9/9）; profile
> `p800-kunlunxin-gems5`, `cuda:1` = 物理 XPU2。前置取证:
> probes/p800_dense_sparse_probe.py（PR for issue #65 分支）。

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape×三 dtype×bias 组合 + 非连续 + 1D weight + 梯度 + 哨兵 | ✅ max_rel_err 7.8e-3（GEMM 档内）; TFLOPS 254 |
| op | AutogradCUDA 注册/拦截 + F.linear routing boundary 断言 + inference_mode 边界 | ✅ 拦截 6 次; F.linear 0 命中如实记录（torch_xmlir → hydrax） |
| framework | mini FFN consumer 基线/注入双跑（aten 宿主直调注入） | ✅ logits/grad diff 0.0; 注入 8 次 |

### 黄金校验（profile p800-kunlunxin-gems5）

```
[linear:native@cuda:1] 146/146 PASS, worst_rel=7.812e-03
```

一键三层存档: [example_p800-kunlunxin.log](example_p800-kunlunxin.log)；性能: [perf_linear_p800-kunlunxin.json](perf_linear_p800-kunlunxin.json)。
