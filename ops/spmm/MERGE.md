# 多平台合并流程（MERGE）— spmm

> 新平台实现合入本目录的固定流程。范式实证: thead-ppu（PR for #57, 首平台）
> → p800-kunlunxin（PR for #66）。核心原则: **黄金/测试/注册链复用, 只写
> kernel 本体**（`kernel/platform.py` 中性 facade 路由）。

## 七步流程（p800-kunlunxin 实际执行记录）

1. **黄金复用**: `goldendata/` 平台无关（CPU 生成, 24 例）, 新平台直接跑
   `script/check_accuracy.py --profile p800-kunlunxin`——不过黄金不谈合并
   （实测 24/24 PASS, worst 3.9e-3）
2. **kernel 本体**: `kernel/p800_kunlunxin.py`——`spmm` / `spmm_backward` /
   `PLATFORM` / `_DEVICE_PROBE` 四件套（index_add 组合 + fp32 累加分块,
   `SPMM_P800_CHUNK_ELEMS` 环境变量; 取证见 probes/p800_dense_sparse_report.md）
3. **facade**: `kernel/platform.py`——`PLATFORM_MODULES` 映射 + 中性
   `spmm` / `spmm_backward`（thead_ppu 加中性别名, 行为不变）
4. **register 选择器**: `register.py` 的 `_BACKENDS` 加一行 + AutogradCUDA/CUDA
   双候选按**栈身份**路由（torch_xmlir 可导入 → p800; 设备名含 PPU → thead;
   进程级缓存, embedding 同款）——CSR 张量的拦截键两平台同为 `AutogradCUDA`
5. **_profile 探测链**: `_profile.py` 加 p800 分支（默认 `cuda:1`, 环境变量
   `SPMM_TEST_DEVICE` 可覆盖; 自动探测链 mlu → xmlir → PPU → npu → cpu 与
   sdpa/embedding 对齐）
6. **三层验证**: `python3 example.py p800-kunlunxin` 一键（kernel / op /
   framework 全绿）; `script/gowalla_replica.py` baseline/injected 双跑;
   `python3 ops/test_packaging.py` 全算子包化扫描
7. **文档同步**: README / REPORT 平台列、reports/ 增量、本文件与
   PLATFORM.md §2、catalog.yaml、env lock、CHANGELOG

## 验证矩阵终态（两平台）

| 层 | 命令 | 结果 |
|---|---|---|
| kernel（thead-ppu） | `python3 test/kernel_level.py thead-ppu` | PR for #57 已交付（ppu 侧记录） |
| kernel（p800-kunlunxin） | `python3 test/kernel_level.py p800-kunlunxin` | ✅ max_err 1.95e-3（bf16 档内）; 分块 vs 不分块 diff=0 |
| op（p800-kunlunxin） | `python3 test/op_level.py p800-kunlunxin` | ✅ 拦截 5 次; 稠密 mm 不受扰; 反向 dB 对拍; inference_mode 边界如实记录 |
| framework（p800-kunlunxin） | `python3 test/framework_level.py p800-kunlunxin` | ✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次命中 |
| Gowalla replica（p800-kunlunxin） | `script/gowalla_compare.py` 对照三份归档 | 20 步 loss 逐值一致，分块和不分块注入各命中 40 次。[步时、显存与原始数据](reports/performance.md) |
| 黄金（CPU 生成, 双平台共用） | `script/check_accuracy.py` | ✅ 24/24, worst 3.9e-3 |
| 包化共存 | `python3 ops/test_packaging.py` | P800 容器缺少 `torch_npu`，完整检查在导入阶段退出。[测试报告](reports/test-report.md) |

## 合并冲突解决范式

- 文档冲突: 双方内容**并列**（PLATFORM.md 按平台分节）, 不删任何一方
- 代码冲突: 统一采 **platform facade** 新范式（`kernel/platform.py` 中性
  API; 旧 `_load_backend` / 裸 `from kernel.thead_ppu import` 全部迁移）
- rebase 后必须: 本机全链回归 + `ops/test_packaging.py`（多算子同进程）
  双绿才可合并


## Ascend 910 合入记录（issue #74, 2026-12-08）

- `kernel/ascend910.py`: index_add 组合（searchsorted 行展开 + fp32 累加
  分块 `SPMM_ASCEND_CHUNK_ELEMS`）; 双键注册。
- 原生 `SparseCsrnpu` 缺口真机复现; 三层/黄金/性能全绿;
  Gowalla 形态训练步闭环 PASS（reports/ascend910.md）。
- 缺件: ops-sparse arch22 原件、910C 历史 Gowalla 报告、
  FlagScale+Torch-FL 训练入口（issue #74 第 2 条要求登记）。
