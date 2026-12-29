# 算子总体报告: contiguous

| 项 | 值 |
|---|---|
| 算子名称 | `contiguous` |
| 语义 | [reference.py](reference.py)（原生 `.contiguous`，位级标准） |
| 硬件平台 | **3 个**：Cambricon MLU590（profile `cambricon`，torch_mlu；A1 canonical `AutogradPrivateUse1`，兼容 `PrivateUse1`）· p800-kunlunxin（P800 / XMLIR；A1 canonical `AutogradCUDA`，兼容 `CUDA`）· Huawei Ascend 910C（profile `ascend910`，`Ascend 910_9382` / `torch_npu`；A1 双键 `AutogradPrivateUse1 + PrivateUse1`） |
| 目标设备 / 路线 | `cambricon`（MLU590-M9）/ `p800-kunlunxin`（P800）/ `ascend910`（Ascend 910C）/ **A1** |
| 日期 / 状态 | 2026-09-18 定稿 / 2026-10-12 注册契约同步 / 2026-10-22 P800 交付 / 2026-10-26 复验 / 2026-12-25 ascend910 交付 |

## ascend910（Ascend 910C / Ascend 910_9382）接入（2026-12-25 交付）

| 项 | 结论 |
|---|---|
| 硬件与软件栈 | `Ascend 910_9382`（64 GB HBM，CANN 9.0.0）· Python 3.11.15 · `torch 2.10.0+cpu` · `torch_npu 2.10.0` · FlagTree `triton 3.5.1` |
| A1 拦截 key | 双键绑定 `AutogradPrivateUse1 + PrivateUse1`（附 `_ContiguousAutogradFn` 反向节点，覆盖 `eager` / `no_grad` / `autograd` / `inference_mode` 且单次计数、零告警） |
| 实现路径 | FlagAKA 生成多路径 Triton（[kernel/ascend910.py](kernel/ascend910.py)：批量化 2D `tl.trans` 硬件 UB 片上转置核 + 多行打包尾轴 MTE 采集核 + 1D~8D gather 核） |
| 三层验证 | `python3 example.py ascend910` 全绿（kernel `max_err=0.0` + 全整型/布尔扩展通过；op 层拦截 + `autograd` + `inference_mode` 通过；framework 子进程消费命中 1 次、输出逐位一致，等级 C1） |
| 黄金 | **114/114**，0 fail（`abs=0.00e+00`，`view` 用例在 NPU 上真实保持非连续步长） |
| 性能门禁 | 空闲 NPU 两轮复测：`perf_compare --device ascend910` = **OK**（FAIL 0 / WARN 0 / NEW 0） |

| 性能门禁用例（`perf_run`，8192×8192 fp32 转置→连续） | 基线延迟 (ms) | 复测延迟 (ms) | 有效带宽 (GB/s) |
|---|---:|---:|---:|
| `ops.contiguous.reference`（`NPUNativeFunctions::contiguous`） | 0.620 | 0.621 | 864.5 |
| `ops.contiguous.torch` | 0.622 | 0.621 | 864.5 |
| `ops.contiguous.triton`（自研 [kernel/ascend910.py](kernel/ascend910.py)） | 0.902 | 0.864 | 621.4 |

**ascend910 绑定与 `NPUNativeFunctions::contiguous` 对比结论**（全形状表见 [reports/performance.md](reports/performance.md)）：
- 经 `(BN, BM)` MTE2 突发加载 + AIV UB `tl.trans` 片上转置 + `(BM, BN)` MTE3 突发写回调优后，大尺寸 HBM 2D 转置达 `NPUNativeFunctions::contiguous` 的 **`67%–86%`**（`16384×8192 fp32 .t()` `606.2 GB/s` = **`85.8%`**，`8192² bf16 .t()` `540.2 GB/s` = **`84.2%`**，`8192² fp16 .t()` `525.4 GB/s` = **`80.7%`**），已连续别名快路径与原生一致（`~13.9 µs` vs `12.1 µs`）；
- 上游 `FlagGems.contiguous` 在 Route-A 标准运行镜像上因底层 `copy_` `@pointwise_dynamic` 生成动态循环触发 `No module named 'shmem'` 编译失败；自研实现在 FlagAKA ABBA 评测中较无循环基线几何平均提速 **`10.19x`**（4D NHWC 转连续提速 **`29.95x`**）。

## p800-kunlunxin 接入（2026-10-22 交付 / 2026-10-26 复验）

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | Triton |
| 三层验证 | `python3 example.py p800-kunlunxin` 全绿；op 层拦截 5 次 |
| 应用层 C2 | 真实 vLLM 0.13.0 + vllm_fl 0.1.0 + Qwen2.5-0.5B-Instruct；命中 2208 次，输出 token ids 逐位一致（`USE_FLAGGEMS=0`，中央 harness） |
| 黄金 | 114/114，0 fail |
| 性能门禁 | 空闲 P800 两轮复测：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0） |

| 性能用例 | 延迟 (ms) |
|---|---:|
| reference | 0.367 |
| torch | 0.366 |
| triton | 59.244 |

**P800 绑定结论**：连续性用例 0.367 ms 与原生持平；转置路径 59.24 ms（约 9.1 GB/s），正确性无损，后续可按 XMLIR 重调 2D swizzle。
## 实现矩阵（三级）

| 开发级别 | 文件 | 状态 |
|---|---|---|
| torch 级 | [kernel/torch_level.py](kernel/torch_level.py) | ✅ |
| Triton 级 | [kernel/triton_level.py](kernel/triton_level.py) · [kernel/ascend910.py](kernel/ascend910.py) | ✅ |
| 硬件级 | [kernel/hardware_level/README.md](kernel/hardware_level/README.md) | ⬜ 置空 |

## 验证矩阵（三层）

| 层级 | 入口 | 结果 | 详细 |
|---|---|---|---|
| 一键三层 | `python3 example.py cambricon` | ✅ | — |
| kernel 层 | `test/kernel_level.py` | ✅ | [reports/accuracy.md](reports/accuracy.md) |
| 框架层 | `test/op_level.py` | ✅ | — |
| 应用层 | `test/framework_level.py` | ✅（等价 torch API） | — |
| 黄金 | `script/gen_golden.py` + `check_accuracy.py` | ✅ 114/114 | [goldendata/](goldendata/README.md) |
| 性能 | perf 门禁 | ✅ | [reports/performance.md](reports/performance.md) |

## 2026-10-12 注册契约同步

- `register_a1` 支持 `counter["n"]` 拦截计数与显式 `platform`。
- canonical key 为 `AutogradPrivateUse1`，`PrivateUse1` 作为旧 profile /
  单算子脚本态兼容 key。
- `contiguous` 的实现导入为包态优先、脚本态 fallback，包入口使用
  `from ops.contiguous import register_a1`。
- PR #25 聚合复验覆盖 MLU 基础算子契约与代表性真实 vLLM A1 注入；本算子目录的应用层仍是等价 torch API，不能据此宣称本算子已由真实 vLLM 单独消费。

## 关键数字

| 指标 | 自研 Triton | 原生 |
|---|---|---|
| 精度（114 组） | **0**（位级一致） | 0 |
| 8192² fp32 转置→连续 | 0.305 ms | **0.254 ms** |
| 别名 / 连续性 / 哨兵 | ✅ / ✅ / ✅ | — |

## 结论与遗留

适用层验证通过（C1 等价 torch API）、黄金 114/114、别名语义正确。转置性能经 2D swiz 分块修复，
从 21 GB/s 提升到 1762 GB/s（~80x），仍比原生慢 ~20%。
遗留: rank≥3 分块、channels_last 自研、真实 vLLM 应用层。

## 交付物清单

| 交付物 | 位置 |
|---|---|
| 开发报告 | [reports/development.md](reports/development.md) |
| 测试报告 | [reports/test-report.md](reports/test-report.md) |
| 精度分册 | [reports/accuracy.md](reports/accuracy.md) |
| 性能分册 | [reports/performance.md](reports/performance.md) |
