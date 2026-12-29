# 算子测试报告: _to_copy

| 项 | 值 |
|---|---|
| 算子 / 路线 / 级别 | `_to_copy` / A1 / Triton 级 |
| 目标设备 / 日期 | `ascend910`（Huawei Ascend 910C / `Ascend 910_9382`）/ 2026-12-25 |
| 结论 | **通过** |

## 1. 测试范围

| 层级 | 覆盖 | 入口 | 结果 |
|---|---|---|---|
| kernel 层 | ✅ | `python3 test/kernel_level.py ascend910` | PASS（`max_err=0.0`，哨兵通过） |
| 框架层 | ✅ | `python3 test/op_level.py ascend910` | PASS（`_to_copy` / `.out` / `H2D` / `D2H` / `autograd` / `inference_mode` 全命中） |
| 应用层 | ✅（等价 C1） | `python3 test/framework_level.py ascend910` | PASS（混合精度 RMSNorm 子进程命中 2 次，输出逐位一致） |
| 黄金回归 | ✅ | `script/gen_golden.py` + `check_accuracy.py` | **126/126**（0 fail，`abs=0.00e+00`） |
| 全 dtype 矩阵 | ✅ | 9×9 dtype 对 ×（连续 + 转置 `preserve_format`） | **162/162**（0 fail） |
| 7 算子同进程共存 | ✅ | `copy_ + contiguous + _to_copy + to + embedding + linear + gelu` | PASS（零递归、零 `VariableFallback` 告警、前反向一致） |
| 性能门禁 | ✅ | `scripts/perf_compare.py --device ascend910` | **OK**（FAIL 0 / WARN 0 / NEW 0） |

## 2. 精度与语义契约检查

| 检查项 | 覆盖场景 | 结果 |
|---|---|---|
| 新存储分配契约 | 同 dtype / 异 dtype 均满足 `out is not self` 且 `data_ptr` 独立 | ✅ |
| `memory_format` 步长契约 | NPU `None -> contiguous_format`、`preserve_format` 保留稠密转置/NHWC 步长、`channels_last -> RuntimeError` | ✅ |
| 跨设备零递归传输 | `BackendSelect` `CPU -> NPU` (`H2D`)、`NPU -> CPU` (`D2H`)、`pin_memory=True` | ✅ |
| Autograd & `inference_mode` | `ToCopyBackward0` 反向梯度精确且零告警，`torch.inference_mode()` 精确命中 | ✅ |
| 哨兵检查 | 同输入两次确定性一致、输入扰动 `+1` 输出同步变化 | ✅ |

## 3. 结论

Must 项（三层测试、126/126 黄金、162/162 全 dtype 矩阵、跨算子零递归共存与 `perf_compare` 门禁）**全部通过**。
