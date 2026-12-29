# 算子测试报告: to

| 项 | 值 |
|---|---|
| 算子 / 路线 / 级别 | `to`（四重载）/ A1 / Triton 级 |
| 目标设备 / 日期 | `ascend910`（Huawei Ascend 910C / `Ascend 910_9382`）/ 2026-12-25 |
| 结论 | **通过** |

## 1. 测试范围

| 层级 | 覆盖 | 入口 | 结果 |
|---|---|---|---|
| kernel 层 | ✅ | `python3 test/kernel_level.py ascend910` | PASS（别名 / 新分配 / `to.other` / `H2D`&`D2H` / 哨兵通过） |
| 框架层 | ✅ | `python3 test/op_level.py ascend910` | PASS（四重载单次精确计数、`autograd` 零告警、`inference_mode` 命中） |
| 应用层 | ✅（等价 C1） | `python3 test/framework_level.py ascend910` | PASS（混合精度 RMSNorm 子进程命中 3 次，输出逐位一致） |
| 黄金回归 | ✅ | `script/gen_golden.py` + `check_accuracy.py` | **126/126**（0 fail，`abs=0.00e+00`） |
| 7 算子同进程共存 | ✅ | `copy_ + contiguous + _to_copy + to + embedding + linear + gelu` | PASS（`hits: copy_=1, contiguous=1, _to_copy=3, to=8, embedding=1, linear=1, gelu=1`，梯度误差 `0.0`，告警 `0`） |
| 性能门禁 | ✅ | `scripts/perf_compare.py --device ascend910` | **OK**（FAIL 0 / WARN 0 / NEW 0） |

## 2. 四重载与反向契约核验明细

| 重载 / 机制 | 验证表达式 | 预期行为 | 实测结果 |
|---|---|---|---|
| `aten::to.dtype` | `x.to(torch.float32)` / `x.float()` | 单次计数 + 精确转换 | ✅ |
| `aten::to.device` | `x.to("cpu", torch.float32)` | 单次计数 + PyACL `D2H` | ✅ |
| `aten::to.other` | `xt.to(other_t)` | 单次计数 + 对齐 `other` 的 `dtype`/`device` | ✅ |
| `aten::to.dtype_layout` | `x.to(dtype=..., copy=False/True, memory_format=...)` | `copy=False` 返回 `self`；`copy=True` 新分配存储 | ✅ |
| Autograd 反向 | `(gx.to(torch.float32) * 3.0).sum().backward()` | 零 `VariableFallback` 告警、梯度回投 `gx.dtype` | ✅ |
| `inference_mode` | `with torch.inference_mode(): im_x.to(torch.float32)` | 经 `PrivateUse1` 精确命中 1 次 | ✅ |

## 3. 结论

Must 项（四重载覆盖、三层测试、126/126 黄金、7 算子零递归共存与 `perf_compare` 门禁）**全部通过**。
