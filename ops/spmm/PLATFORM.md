# 平台绑定清单（Platform Binding）— spmm

> 两平台交付: **thead-ppu**（issue #57, 首平台）与 **p800-kunlunxin**
> （issue #66, 本轮新增）。各节记录不可凭直觉搬运的绑定结论; 跨平台移植时
> 逐项重验, 不要把单平台实验结果当成普适行为。可复用（平台无关）:
> `reference.py`（fp64 独立参考）、`goldendata/`（CPU 生成）、`test/` 三层与
> `script/`（`SPMM_PROFILE` / `--profile` 切平台）、A1 注册骨架
> （`register.py`, 自带反向）。

## 1. thead-ppu（issue #57, 首平台）

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, COO 组合反向） |
| 原生缺口 | `cusparseSpMM_bufferSize not implemented`（fp16 稳定/fp32 冷启动不稳定）+ 组合探针 **C++ abort**（returncode -6）——原生不可作生产, 证据见 probes/thead_dense_p0_report.md §三; **C2 锁定栈（torch 2.11.0）同缺口复现**（隔离探针 abort rc=-6, 原始 JSON 见 PR #61 分支 probes/out/thead_dense_p0_probe_full_c2stack_2026-11-28.json; 与 Torch-FL `addmm.out` compressed → cuSPARSE SpMM 委托路径同源, csrc/aten/sparse_csr_ops.cc @892432b） |
| 注册 key | `AutogradCUDA`（thead 范式, COO 组合反向; 该栈 CSR 张量经 AutogradCUDA 拦截可用） |
| 原生缺口 | `cusparseSpMM_bufferSize not implemented`（fp16 稳定/fp32 冷启动不稳定）+ 组合探针 **C++ abort**（returncode -6）——原生不可作生产, 证据见 probes/thead_dense_p0_report.md §三 |
