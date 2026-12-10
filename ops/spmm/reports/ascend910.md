# 平台记录: ascend910（issue #74, 2026-12-08）

> 设备: Ascend910_9382（torch_npu 2.10.0 / CANN 9.0.0 / FlagGems 5.3.5 /
> triton-ascend 3.5.1）· 采集时用空闲物理 chip 2
> （`ASCEND_RT_VISIBLE_DEVICES=2` → 进程内 `npu:0`; profile 锁默认卡 0
> 当日被其他租户 DeepSeek 服务占用）。
> 原始数据: `ops/spmm/reports/perf_spmm_ascend910.json` ·
> `ops/spmm/reports/gowalla_ascend_closure_20261208.json`（分块）·
> `..._full.json`（不分块）· 原生缺口真机原始错误见 §1。

## 1. 原生缺口（真机复现）

```
torch.sparse.mm(CSR, dense):
  NotImplementedError: Could not run 'aten::addmm.out' with arguments from
  the 'SparseCsrnpu' backend. ... 'aten::addmm.out' is only available for
  these backends: [CPU, CUDA, ...]

torch.sparse.mm(COO, dense):
  RuntimeError: CAUTION: The operator 'aten::addmm' is not currently
  supported on the NPU backend.   ERR01007 OPS feature not supported
```

→ 原生 CSR/COO SpMM 在 torch_npu 2.10.0 / CANN 9.0 均不可用；按 issue
#74「原生不可用 → 自建」分支，交付 index_add 组合实现。台账记载的
ops-sparse arch22 实现与固定图 Preprocess 缓存插件**原提交/仓库链接仍
缺**，本交付保留可独立复验部分（kernel/op/framework/黄金/训练步）。

## 2. 实现（`kernel/ascend910.py`）

- 前向: CSR → COO（rows 用 `searchsorted(crow, arange(nnz), right=True)-1`
  生成；与 `repeat_interleave` 逐位等价，CANN 上 5.36M nnz 实测
  654ms → 28ms）+ `out.index_add_`（fp32 累加，重复列自然累加，空行零
  贡献），末尾 cast 回值 dtype。
- 分块: `SPMM_ASCEND_CHUNK_ELEMS`（默认 64M 个 fp32 ≈ 256 MiB），控制
  nnz×N 临时张量峰值；分块只改变累加分组，结果等价（实测 diff 4.77e-7）。
- 反向: d_vals / dB 同式组合；`need_vals/need_dense` 按 autograd 需求
  跳过半边（训练通常只需 dB）。
- 注册: 双键 `AutogradPrivateUse1 + PrivateUse1`；非 CSR 输入按
  **`CompositeImplicitAutograd`** 原生组合回退（绕开本文件注册，避免
  同键递归；原生结果/错误保持、交付计数不增）；混 dtype 显式报错。
- 边界: inference_mode 下 CSR 张量的 dispatch 走 `SparseCsrPrivateUse1`
  而非 `PrivateUse1`，未命中交付实现（真机报原生 `addmm` 缺失）——
  训练/grad 口径不受影响，如实登记；C2 推理非本算子验收范围。

## 3. 三层 + 黄金 + 性能

| 层 | 命令 | 结果 |
|---|---|---|
| kernel | `python3 test/kernel_level.py ascend910` | ✅ max_err 1.95e-3；哨兵确定性+敏感；分块 vs 不分块 diff 2.38e-7；Gowalla 缩样 8192×64×64 0.48ms / 1.42 GFLOPS |
| op | `python3 test/op_level.py ascend910` | ✅ 拦截 5 次；稠密 `mm` 不受扰；反向 dB 对拍；inference_mode 边界如实记录 |
| framework | `python3 test/framework_level.py ascend910` | ✅ 2 层 GCN consumer（4096 节点 fp32）：out/propagation diff 0.0，grad diff ≤7.3e-12，注入 10 次 |
| 黄金 | `python3 script/check_accuracy.py --profile ascend910 --device npu:0` | ✅ 24/24 PASS, worst 3.906e-3 |
| 性能 | `python3 script/bench_perf.py --profile ascend910 --device npu:0 ...` | 修订轮 `index_add` 0.460/0.516/0.267 ms（Gowalla 缩样 ×3，1.45/10.26/5.01 GFLOPS）；原生三项均 `SparseCsrnpu` 错误（如实归档） |

## 4. 小型训练步闭环（Gowalla 形态, issue #74 验收）

`research/gowalla/minimal_train_closure.py --device npu:0 --n 16384
--m 16384 --feature 64 --steps 10 --warmup 3`（同图/同初始权重/同
Adam 设置; baseline = 历史 index_add 回退（repeat_interleave 行展开）,
injected = `torch.sparse.mm` + A1 注册交付实现）:

| 项 | baseline | injected（分块默认） | injected（不分块） |
|---|---:|---:|---:|
| loss 首步 | 327.99548 | 327.99548（loss_rel=0） | 327.99548 |
| dW rel（vs baseline） | — | 1.38e-2 | 1.02e-2 |
| grad rel | — | 8.4e-7 | 3.4e-7 |
| 平均步时（10 步） | 693.1 ms | **75.2 ms（0.109x）** | 75.4 ms |
| 峰值显存 | 2752.0 MB | **646.5 MB** | 2756.0 MB |
| 命中（update/warmup/timed） | 0/0/0 | 1/3/10 | 1/3/10 |
| 判定 | — | **PASS**（loss/dW/grad/NaN-Inf 全过, phase_assert 全真） | **PASS** |

- 加速来自 `searchsorted` 行展开（654ms → 28ms/次）+ 训练只需 dB
  （`need_vals/need_dense` 真实透传，复审第 2 点）；
  分块在不增步时的前提下把峰值从 2756MB 压到 646MB。
- 归档 meta 含完整命令/参数、分块环境与生效值、代码 commit
  `86f67b4` 与 4 份源码 SHA256（复审第 3 点）。
- 真实 Gowalla（LightGCN 70839 节点 / nnz 1,620,256）与 FlagScale +
  Torch-FL 训练入口仍待台账方提供仓库/提交/数据版本；本容器无该训练栈，
  按 issue「找回原件或说明缺哪份材料」口径登记缺件。

## 5. 缺件清单（issue #74 第 2 条）

| 项 | 状态 |
|---|---|
| ops-sparse arch22 原实现仓库/commit/构建加载命令 | **缺**（台账未附） |
| 固定图 Preprocess 缓存插件源码与加载方式 | **缺** |
| 910C 上 Gowalla（特征 64/512）历史测试报告 | **缺**；本次以同构缩样 + 训练步闭环替代复验 |
| FlagScale + Torch-FL 真实训练脚本/数据版本 | **缺**；公开检索未定位（同 #57 结论） |


## 6. 范围边界（复审确认，不得外推）

- `inference_mode` 下 CSR 的 `SparseCsrPrivateUse1` 键未覆盖（训练/grad
  口径不受影响）；
- 台账 ops-sparse arch22 原件、固定图 Preprocess 缓存插件、910C 历史
  Gowalla 报告仍未找回；
- 完整 FlagScale + Torch-FL 训练链不在本次已验证范围。
- 本次仅验收小型单卡训练步（Gowalla 形态 16384×64），**不表述为完整
  训练栈交付**。
