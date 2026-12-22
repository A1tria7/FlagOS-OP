# 精度分册: linear（2026-11-25/26）

## 容差依据（docs/acceptance.md 唯一权威表）

- pointwise 有界输出 → abs: fp32=1e-5(2e-5) / fp16|bf16=1e-2
- GEMM/乘加放大形态 → rel: 5e-2（除以 max|ref|）

## 黄金校验（真机 cuda:6）

```
native: [linear:native@cuda:6] 146/146 PASS, worst_rel=7.752e-03
```

## 误差来源说明

- bf16 量化噪声 ~1e-2（容差档依据）; 参考实现 fp32 内部 + cast 回,
  不把量化噪声当实现误差;
- 累加型算子（GEMM 累加）以独立高精度参考判卷, 消除累加序噪声。

## 边界记录

- 非有限值 parity 以官方 CPU ATen 为锚（+inf 行为的平台分化见 PLATFORM.md）。


## Ascend 910（2026-12-08, issue #72）

- 黄金: 146/146 PASS, worst_rel 7.812e-03（CPU 生成黄金, `--device npu:0`）。
- 原生 vs CPU fp64 / A1 vs 原生 / FlagGems 对照原始数据:
  `probes/out/ascend910_dense_p0_probe.json`（items.native / a1 / flaggems）。
- 边界: 非连续 / 2D/3D / bias / 1D 输入均核对。

## MLU590 / Biren166M CPU 路由校验（2026-12-22）

以下结果只验证两个新后端的形状组合和数值公式，不等同于设备精度验收：

| 平台 | CPU 黄金子集 | 通过 | 最坏相对误差 | 说明 |
|---|---|---:|---:|---|
| MLU590 CPU 路由 | 非 large 用例，FP32/FP16/BF16 | 144/144 | `7.812e-3` | 真机完整黄金见下 |
| Biren166M CPU 路由 | 非 large 用例，FP32/BF16 | 96/96 | `7.812e-3` | 真机完整黄金见下 |

CPU 黄金子集覆盖 2D/3D、非整倍数特征维、有/无 bias 和多种随机种子。
真机完整黄金结果：

- **Biren166M**：`[linear:native@supa:0] 97/97 PASS, worst_rel=8.403e-03`。
  FP16 因 BR10x 不支持而跳过。
- **MLU590**：`[linear:native@mlu:0] 146/146 PASS, worst_rel=7.812e-03`
  （兼容性环境；锁定环境待复验）。

真机复现命令：

```bash
python ops/linear/script/check_accuracy.py --profile mlu590 --impl native
python ops/linear/script/check_accuracy.py --profile biren --impl native
```
