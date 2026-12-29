# 算子总体报告: copy_

| 项 | 值 |
|---|---|
| 算子名称 | `copy_` |
| 语义 | [reference.py](reference.py)（原生 `dst.copy_(src)`，原地，位级标准） |
| 硬件平台 | **3 个**：Cambricon MLU590（profile `cambricon`，torch_mlu；A1 canonical `AutogradPrivateUse1`，兼容 `PrivateUse1`）· p800-kunlunxin（P800 / XMLIR；A1 canonical `AutogradCUDA`，兼容 `CUDA`）· Huawei Ascend 910C（profile `ascend910`，`Ascend 910_9382` / `torch_npu`；A1 入口 `AutogradPrivateUse1` / `PrivateUse1`，绑定 `PrivateUse1`） |
| 目标设备 / 路线 | `cambricon`（MLU590-M9）/ `p800-kunlunxin`（P800）/ `ascend910`（Ascend 910C）/ **A1** |
| 日期 / 状态 | 2026-09-18 定稿 / 2026-10-12 注册契约同步 / 2026-10-22 P800 交付 / 2026-10-26 复验 / 2026-12-24 ascend910 交付 |

## ascend910（Ascend 910C / Ascend 910_9382）接入（2026-12-24 交付）

| 项 | 结论 |
|---|---|
| 硬件与软件栈 | `Ascend 910_9382`（64 GB HBM，CANN 9.0.0）· Python 3.11.15 · `torch 2.10.0+cpu` · `torch_npu 2.10.0` · FlagTree `triton 3.5.1` |
| A1 拦截 key | `register_a1("AutogradPrivateUse1", platform="ascend910")` 底层绑定 `PrivateUse1`（保留 `VariableType::copy_` 的 `CopyBackwards` 与 `_version` 自增，覆盖 `eager` / `no_grad` / `inference_mode` / `autograd`） |
| 实现路径 | FlagAKA 生成多路径 Triton（[kernel/ascend910.py](kernel/ascend910.py)：连续 MTE 突发拷贝 + 2D 转置分块 + Scalar-Unit 尾轴 MTE 广播/cast + PyACL `H2D`/`D2H` 防递归） |
| 三层验证 | `python3 example.py ascend910` 全绿（kernel `max_err=0.0` + 哨兵通过；op 层拦截 9 次；framework 子进程消费命中 1 次、输出逐位一致，等级 C1） |
| 黄金与扩展精度 | 黄金 **78/78**（0 fail，`abs=0.00e+00`）；9×9 全 dtype 对（连续 + 非连续广播）**162/162** 位级一致 |
| 性能门禁 | 空闲 NPU 两轮复测：`perf_compare --device ascend910` = **OK**（FAIL 0 / WARN 0 / NEW 0） |

| 性能用例（8192×8192 fp32） | 延迟 (ms) | 有效带宽 (GB/s) |
|---|---:|---:|
| reference（`torch_npu` `PrivateUse1` C++ 原生 `NPUNativeFunctions::copy_`） | 0.424 | 1266.0 |
| torch | 0.424 | 1265.0 |
| triton（自研 [kernel/ascend910.py](kernel/ascend910.py)） | 0.491 | 1093.7 |

**ascend910 绑定与 `NPUNativeFunctions::copy_` 对比结论**（全路径明细见 [reports/performance.md](reports/performance.md)）：
- 未注册 A1（或回退原生）时，`aten::copy_` 走 `torch_npu` 在 `PrivateUse1` 注册的 C++ 原生入口 `NPUNativeFunctions::copy_`（连续同 dtype 走硬件异步 DMA `aclrtMemcpyAsync`，异 dtype / 广播 / 转置走 `aclnnInplaceCopy`，跨设备走 `copy_h2d` / `copy_d2h`）。
- 在穿透 910C 双 Die `192 MB` L2 Cache 的真实 HBM3 带宽区间：自研 Triton 连续搬运达 **`1052–1186 GB/s`**（达 `NPUNativeFunctions::copy_` 的 **`85%–93%`**，其中 `8192² fp32` `1093.7 GB/s` = `86.4%`，`16384×8192 fp32` `1185.7 GB/s` = `93.5%`），`fp16` 2D 转置与跨 dtype Cast 达 **`57%–67%`**，跨设备 PyACL `H2D` / `D2H` 达 **`95%` / `97%`**；中小张量（`< 192 MB` L2 驻留）主要受 Python + Triton 固定启动开销（`~65–75 µs` vs C++ `~7–15 µs`）约束。
- 对比同为 Python+Triton 路线的上游 FlagGems `copy_`：自研核在连续 HBM 搬运快 **`1.66x–4.34x`**、2D 转置快 **`3.78x–9.66x`**、跨 dtype Cast / 大广播快 **`1.15x–1.45x`**；A1 分发额外开销仅 `+5.3~14.2 µs`。

## p800-kunlunxin 接入（2026-10-22 交付 / 2026-10-26 复验）

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | Triton（P800 dst=bf16 且 src 非 bf16 时先原生 type_as 转换） |
| 三层验证 | `python3 example.py p800-kunlunxin` 全绿；op 层拦截 4 次 |
| 黄金 | 78/78，0 fail |
| 性能门禁 | 空闲 P800 两轮复测：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0） |

| 性能用例 | 延迟 (ms) |
|---|---:|
| reference | 0.245 |
| torch | 0.365 |
| triton | 0.482 |

**P800 绑定结论**：自研 Triton 0.482 ms / 原生 0.245 ms（约 0.51x）；bf16 写出兜底路径功能正确，性能瓶颈同 clone。

## 实现矩阵（三级）

| 开发级别 | 文件 | 状态 |
|---|---|---|
| torch 级 | [kernel/torch_level.py](kernel/torch_level.py) | ✅ |
| Triton 级 | [kernel/triton_level.py](kernel/triton_level.py) · [kernel/ascend910.py](kernel/ascend910.py) | ✅ |
| 硬件级 | [kernel/hardware_level/README.md](kernel/hardware_level/README.md) | ⬜ 置空 |

## 验证矩阵（三层）

| 层级 | 入口 | 结果 | 详细 |
|---|---|---|---|
| 一键三层 | `python3 example.py cambricon` / `p800-kunlunxin` / `ascend910` | ✅ | — |
| kernel 层 | `test/kernel_level.py` | ✅ | [reports/accuracy.md](reports/accuracy.md) |
| 框架层 | `test/op_level.py` | ✅ | — |
| 应用层 | `test/framework_level.py` | ✅（等价 torch API，C1） | — |
| 黄金 | `script/gen_golden.py` + `check_accuracy.py` | ✅ 78/78 | [goldendata/](goldendata/README.md) |
| 性能 | perf 门禁 | ✅ | [reports/performance.md](reports/performance.md) |

## 2026-10-12 注册契约同步

- `register_a1` 支持 `counter["n"]` 拦截计数与显式 `platform`。
- canonical key 为 `AutogradPrivateUse1`，`PrivateUse1` 作为旧 profile /
  单算子脚本态兼容 key。
- `copy_` 的实现导入为包态优先、脚本态 fallback，包入口使用
  `from ops.copy_ import register_a1`。
- PR #25 聚合复验覆盖 MLU 基础算子契约与代表性真实 vLLM A1 注入；本算子目录的应用层仍是等价 torch API，不能据此宣称本算子已由真实 vLLM 单独消费。

## 关键数字

| 指标 | 自研 Triton | 原生 |
|---|---|---|
| 精度（78 组） | **0**（位级一致） | 0 |
| 8192² fp32 原地拷贝 | 0.242 ms | **0.237 ms** |
| 原地返回 / 广播 / 哨兵 | ✅ / ✅ / ✅ | — |

## 结论与遗留

适用层验证通过（C1 等价 torch API）、黄金 78/78、原地/广播/cast 语义正确，性能与原生持平。
遗留: 高 rank 分块、真实 vLLM 应用层。注意 copy_ 全局注册侵入性强，
编排里框架层用子进程隔离。

## A1 注入排除边界（P800 4.2 C2 实测，2026-10-26）

P800 bf16 兜底路径会经 `aten::type_as` / `Tensor.to` 转换，而两者内部
重新进入已注册的 `copy_`；当 `FLAGOS_A1_OPS` 同时含 `copy_` 与 `type_as`
时会形成 `copy_ ↔ type_as/to` 无限递归。这是 4.2 栈真实 vLLM C2
复验得到的编排边界，本 PR 只记录该边界，不修改 vLLM 编排代码。

边界约定：

- 框架级 `FLAGOS_A1_OPS` 默认列表**不含** `copy_`（与 `empty`/`detach_`/
  `result_type` 同类「按设计不注入」）；
- 单算子三层、黄金和性能验证不受影响；这些路径不经真实 vLLM 编排；
- 5.0 栈本轮 C2（#39）未注入 `copy_`，未触发；
- 若未来要放开，需先在 `type_as`/`to` 侧切断对 `copy_` 的再入
  （或改注册为「已注册不拦截」），不能仅靠约定；
- 调试时若怀疑递归，用 `A1_OPS_DEBUG=1` 看 A1 dispatch 日志里
  `copy_` 是否被 `type_as/to` 间接重入。

详见 [P800 基础 aten 接入复审记录（PR #42）](https://github.com/FLAG-OP/FlagOS-OP/pull/42)。

## 交付物清单

| 交付物 | 位置 |
|---|---|
| 开发报告 | [reports/development.md](reports/development.md) |
| 测试报告 | [reports/test-report.md](reports/test-report.md) |
| 精度分册 | [reports/accuracy.md](reports/accuracy.md) |
| 性能分册 | [reports/performance.md](reports/performance.md) |
