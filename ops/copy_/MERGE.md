# 多平台合并流程（MERGE）— copy_

> 新平台实现合入本目录的固定流程。核心原则：**黄金 / 测试 / 注册链复用，
> 只写设备相关分支**。

## 七步流程

1. **黄金复用**：`goldendata/` 平台无关（CPU 生成），新平台直接跑
   `script/check_accuracy.py`——不过黄金不谈合并。
2. **实现本体**：Triton 级补 `kernel/triton_level.py` 的设备分支；
   torch 级复用 `kernel/torch_level.py`。
3. **注册选择器**：`register.py` 的 `_BACKENDS` 增加平台名与
   dispatch key 映射（P800：`AutogradCUDA` / `CUDA`）。
4. **设备探测**：`_DEVICE_PROBE` 增加 P800 分支
   （`torch_xmlir` + `torch.cuda.is_available()`）。
5. **三层验证**：`python3 example.py p800-kunlunxin` 一键。
6. **黄金与性能**：跑 `script/check_accuracy.py` 与
   `scripts/perf_run.py --device p800-kunlunxin --update-baseline`。
7. **文档同步**：`PLATFORM.md` / `MERGE.md`、`ops/catalog.yaml`、
   `ops/README.md`、`REPORT.md` 平台列。

## 验证矩阵（copy_ / p800-kunlunxin）

| 层 | 命令 | 结果 |
|---|---|---|
| kernel | `python3 test/kernel_level.py p800-kunlunxin` | PASS |
| op | `python3 test/op_level.py p800-kunlunxin` | PASS |
| 应用 | `python3 example.py p800-kunlunxin` | 三层全绿 |
| 黄金 | `python3 script/check_accuracy.py --impl triton --device cuda:1` | 78/78，0 fail |
| 性能 | `python3 scripts/perf_run.py --device p800-kunlunxin --pattern "ops.copy_." --update-baseline` | `perf_compare` OK |

## 验证矩阵（copy_ / ascend910）

| 层 | 命令 | 结果 |
|---|---|---|
| kernel | `python3 test/kernel_level.py ascend910` | PASS（含扩展整型/bool/转置/重叠契约） |
| op | `python3 test/op_level.py ascend910` | PASS（拦截 9 次，含 H2D/D2H 与 `_version`） |
| 应用 | `python3 example.py ascend910` | 三层全绿 |
| 黄金 | `python3 script/check_accuracy.py --impl triton --device npu:0` | 78/78，0 fail（`abs=0.00e+00`） |
| 性能 | `python3 scripts/perf_run.py --device ascend910 --pattern "ops.copy_." --update-baseline` | `perf_compare` OK（FAIL 0 / WARN 0 / NEW 0） |

## 平台差异与兜底

- **p800-kunlunxin**：dst=bf16 且 src 非 bf16 时先用原生 type_as 转换；P800 原生 copy_ 广播路径实测错值，reference 已物化广播源后判卷。
- **ascend910**：`npu` 张量路由至独立模块 [kernel/ascend910.py](kernel/ascend910.py)（不触碰 MLU / P800 分支）；`register_a1` 按活跃栈区分 `ascend910` 与 `cambricon` 同名 `AutogradPrivateUse1` / `PrivateUse1`，并在昇腾侧绑定 `PrivateUse1`；跨设备 `cpu <-> npu` 经 PyACL `acl.rt.memcpy_async` 直传防递归；`bf16 <-> int/bool` 经 `fp32` 两阶段 kernel 桥接。
