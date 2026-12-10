# 测试报告: spmm

## 平台 1: thead-ppu（issue #57, 2026-11-25/27, 真机 卡 6）

### 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_err': 0.0008873115, 'sentinel': 'deterministic+sensitive', 'nnz': 5330, 'latency_ms': 0.1208, 'GFLOPS' |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::_sparse_mm@AutogradCUDA', 'intercepted_calls': 5, 'dense_mm_untouched': True, 'inferen |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': '2-layer GCN feature propagation (fp32, 4k nodes)', 'out_diff': 2.2351741790771484e-08, 'propag |
| 黄金 | CPU 权威黄金真机校验 | ✅ native: spmm: native @ cuda:6 24 / 24 PASS, worst=9.533e-04 |

### op 层拦截证据

```
{'ok': True, 'registered': 'aten::_sparse_mm@AutogradCUDA', 'intercepted_calls': 5, 'dense_mm_untouched': True, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

### 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）
- 2026-11-27 复审回归: baseline/injected 独立子进程、固定同输入/权重；
  baseline 命中 0，injected 10 次；模型输出 diff `2.2352e-8`，
  2 步传播 diff `5.8208e-10`；`w1/w2` grad diff 分别
  `1.0914e-11` / `2.1828e-11` 且 finite。
- fp16 反向溢出反例（`2*60000 + 2*(-60000)`）升 fp32 归约后
  `d_vals=0`，无 NaN。

## 平台 2: p800-kunlunxin-gems5（issue #66, 2026-11-30, 真机物理 XPU2）

> 环境: dev 容器 `flagos-p800-gems5-vllm0202-dev`
> （`check_env.py --device p800-kunlunxin-gems5` 9/9）; profile `p800-kunlunxin-gems5`,
> `cuda:1` = 物理 XPU2。前置取证（原生缺口/上游对照）见
> probes/p800_dense_sparse_probe.py（PR for issue #65 分支）的
> `sparse_mm_native` / `sparse_upstream_triton` 两项。

### 范围矩阵（profile `p800-kunlunxin-gems5`）

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 台账尺寸 N=64/512 + Gowalla 形态 + 非整倍数 K + 小 N × 三 dtype；空行/重复列/无序索引；反向 d_vals/dB；fp16 溢出反例；哨兵；**累加分块 vs 不分块等价** | ✅ {'ok': True, 'max_err': 0.001953125, 'sentinel': 'deterministic+sensitive', 'nnz': 5330, 'latency_ms': 0.3927, 'chunking': 'chunk4096x16_vs_full_diff=0.00e+00', 'GFLOPS': 1.74} |
| op | 注册/拦截/counter + 精度不变形 + 反向 dB 对拍 + 稠密 mm 不受扰 + inference_mode 边界 + p800 空形状/混 dtype 边界（评审 2026-11-30 第 2 点） | ✅ {'ok': True, 'registered': 'aten::_sparse_mm@AutogradCUDA', 'intercepted_calls': 5, 'dense_mm_untouched': True, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）; inference_mode 调用异常: RuntimeError: CUDA error: initialization error when calling `cusparseCreate(handle)`', 'boundary': 'empty-dense/empty-nnz/mixed-dtype OK'} |
| framework | 2 层 GCN consumer 基线（index_add 回退）/注入（A1 + torch.sparse.mm）双跑 | ✅ {'ok': True, 'consumer': '2-layer GCN feature propagation (fp32, 4k nodes)', 'out_diff': 0.0, 'propagation_diff': 0.0, 'grad_diff': [0.0, 0.0], 'injected_calls': 10} |
| 黄金 | CPU 权威黄金（24 例）真机校验 | ✅ `spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03` |

### op 层拦截证据（profile `p800-kunlunxin-gems5`）

```
{'ok': True, 'registered': 'aten::_sparse_mm@AutogradCUDA', 'intercepted_calls': 5,
 'dense_mm_untouched': True,
 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）; inference_mode 调用异常: RuntimeError: CUDA error: initialization error when calling `cusparseCreate(handle)`'}
```

inference_mode 穿透调用在 p800 上抛错（无原生可回退）——平台边界如实记录,
不算失败（known-issues #19.3）。

### Gowalla 形态训练步 replica（profile `p800-kunlunxin-gems5`, 评审后重测 2026-12-01）

16384 节点 × 64 维、密度 0.004（nnz ≈ 107.4 万, nnz×dim ≈ 68.7M > 默认分块
阈值 67.1M → **实际 2 块**; 评审要求的多块输入）、20 步 SGD、固定图/权重/
种子、独立进程三跑（评审 2026-11-30 第 3 点: 峰值重置移到构图完成并释放
稠密临时量之后——先前 2053 MiB 记录混入构图开销）:

| 指标 | baseline（index_add） | injected 分块（2 块） | injected 不分块 |
|---|---|---|---|
| loss 首步 / 末步 | -2.2580e-05 / -2.2600e-05 | **相同**（轨迹逐值一致） | **相同** |
| 平均步时 | 134.3 ms | 137.9 ms（+2.7%） | 137.6 ms（+2.5%） |
| 峰值显存 | 827.7 MiB | 812.7 MiB | 831.6 MiB |
| SpMM 命中 | 0（显式 index_add, 不经注册） | 40（aten 命中） | 40 |

分块收益实证: 同精度下峰值显存 -18.9 MiB（831.6 → 812.7）, 步时开销 +0.3 ms
（+0.2%, 对照不分块）; 三跑 loss 轨迹逐位一致（同图同种子跨进程）。

原始 JSON（评审要求 baseline/injected 双存档; 命名避开 `.gitignore`
`*_baseline.json` 规则）:
[gowalla_p800_base.json](gowalla_p800_base.json) ·
[gowalla_p800_inj_chunked.json](gowalla_p800_inj_chunked.json) ·
[gowalla_p800_inj_full.json](gowalla_p800_inj_full.json)
（历史首轮 2053 MiB 记录按评审口径作废, 原因见上; 注入产物
gowalla_replica_p800-kunlunxin_injected.json 为首轮存档, 保留对照）。

**验收口径（平台侧决定 2026-12-01）**: 训练验收以本 replica 为准——简单训练
步骤 + 虚拟数据, 核心指标为**精度与性能**, 两者均已达标且存档:

- 精度: baseline/injected 同图同种子跨进程 loss 轨迹**逐位一致**;
  模型输出 diff 0.0、两步传播 diff 0.0、`w1/w2` 梯度 diff 0.0;
  CPU 稀疏 autograd 参考 dB 对拍 err < 1e-4。
- 性能: 步时（baseline 134.3 ms / injected 137.9 ms, 开销 +2.7%）;
  峰值显存（827.7 / 812.7 / 831.6 MiB——分块较不分块 -18.9 MiB）;
  实际分块 2 块（阈值边界实证）。

真实 Gowalla 训练链（FlagScale + Torch-FL 训练入口）为**后续可选加强项**,
不再作为本 PR 合并阻塞: 公开 FlagScale 源检索不到 Gowalla/LightGCN 训练
代码, 本容器亦无 FlagScale 与 Gowalla 数据——入口与环境需由台账方提供,
提供后可在同配置下补 baseline/injected 双跑（C2 加强归档, 非阻塞）。

### 包化回归

`python3 ops/test_packaging.py`: 本容器因缺 `torch_npu` 在模块导入期失败
（rc=1, ModuleNotFoundError）——与 main 完全相同（docs/operator-catalog.md
「明确保留 2」的在册环境限制, 非本 PR 回归）; 其余回归见单测
`pytest tests/unit -q`（179 passed）。


## 平台 3: ascend910（issue #74, 2026-12-08）

> 环境: Ascend910_9382 / CANN 9.0.0 / torch_npu 2.10.0 / FlagGems 5.3.5;
> 物理 chip 2（`ASCEND_RT_VISIBLE_DEVICES=2`，profile 锁默认卡被租户占用）。

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数 K）× 三 dtype + 空行/重复列/无序索引 + fp16 反向溢出反例 + 分块等价 + 哨兵 | ✅ max_err 1.95e-3; 分块 diff 2.38e-7; 8192×64×64 0.48ms / 1.42 GFLOPS |
| op | 双键注册/拦截/counter + 反向 dB 对拍 + 稠密 mm 不受扰 + inference_mode 边界 | ✅ 拦截 5 次; `dense_mm_untouched=True`; inference_mode 原生缺失如实记录 |
| framework | 2 层 GCN consumer（4096 节点 fp32）baseline(index_add 回退)/injected 双跑 | ✅ out/propagation diff 0.0; grad diff ≤7.3e-12; injected 10 次 |
| 黄金 | CPU 权威黄金 24 例 | ✅ 24/24 PASS, worst 3.906e-3 |
| 性能 | 三组 Gowalla 缩样 | 修订轮 `index_add` 0.460/0.516/0.267 ms（1.45/10.26/5.01 GFLOPS）; 原生三项 `SparseCsrnpu` 错误（归档） |
| 训练步闭环 | 16384×64, 10 步, 同图/权重/优化器 | ✅ PASS; 75.2ms vs 693.1ms; 分块峰值 646.5MB（不分块 2756.0MB） |

复现命令与原始 JSON: [ascend910.md](ascend910.md)。
