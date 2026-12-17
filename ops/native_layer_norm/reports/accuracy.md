# 精度分册: native_layer_norm（2026-11-25/26）

## 容差依据（docs/acceptance.md 唯一权威表）

- pointwise 有界输出 → abs: fp32=1e-5(2e-5) / fp16|bf16=1e-2
- GEMM/乘加放大形态 → rel: 5e-2（除以 max|ref|）

## 黄金校验（真机 cuda:6）

```
native: native_layer_norm: native @ cuda:6 24 / 24 PASS, worst=4.883e-04
```

## 误差来源说明

- bf16 量化噪声 ~1e-2（容差档依据）; 参考实现 fp32 内部 + cast 回,
  不把量化噪声当实现误差;
- 累加型算子（归一化统计累加）以独立高精度参考判卷, 消除累加序噪声。

## 边界记录

- 非有限值 parity 以官方 CPU ATen 为锚（+inf 行为的平台分化见 PLATFORM.md）。


## Ascend 910（2026-12-08, issue #72）

- 黄金: 24/24 PASS, worst 2.441e-04（CPU 生成黄金, `--device npu:0`）。
- 原生 vs CPU fp64 / A1 vs 原生 / FlagGems 对照原始数据:
  `probes/out/ascend910_dense_p0_probe.json`（items.native / a1 / flaggems）。
- 边界: 三元组 out/mean/rstd；统计量 fp32、形状 (B,...,1) 真机核对。
