# 多平台合并流程（MERGE）— contiguous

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

## 验证矩阵（contiguous / p800-kunlunxin）

| 层 | 命令 | 结果 |
|---|---|---|
| kernel | `python3 test/kernel_level.py p800-kunlunxin` | PASS |
| op | `python3 test/op_level.py p800-kunlunxin` | PASS |
| 应用 | `python3 example.py p800-kunlunxin` | 三层全绿 |
| 黄金 | `python3 script/check_accuracy.py --impl triton --device cuda:1` | 114/114，0 fail |
| 性能 | `python3 scripts/perf_run.py --device p800-kunlunxin --pattern "ops.contiguous." --update-baseline` | `perf_compare` OK |

## 平台差异与兜底

- 转置路径在 P800 较慢（约 60.2 ms / 8.9 GB/s），正确性无损；后续可针对 XMLIR 重调 2D swizzle。
- Ascend 910C（`ascend910`）经 `kernel/ascend910.py` 接入：双键绑定 `AutogradPrivateUse1 + PrivateUse1`，`python3 example.py ascend910` 三层全绿，黄金 `114/114`（`abs=0.00e+00`），`perf_compare --device ascend910` OK。
