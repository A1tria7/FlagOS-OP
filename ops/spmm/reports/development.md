# 开发报告: spmm（issue #57, 2026-11-25/26）

## 1. 语义定义
CSR × dense（torch.sparse.mm 入口; Gowalla 训练链路消费位）。参考实现 `reference.py`（fp32 内部精度 + cast 回,
docs/acceptance.md 参考实现约定）; 判卷口径见 accuracy.md。

## 2. 实现选型
index_add 组合自建（COO gather + fp32 累加; COO 组合反向）。选型依据（真机探针 probes/thead_dense_p0_probe.py, 卡6）:
- 原生可用性与精度取证 → 复用/自研裁定;
- redispatch 键口径: **后端键 CUDA** 与直调逐位一致;
  CompositeExplicitAutograd 落 ATen 组合分解, 半精度分化（bf16 LN 差 0.031 实证）;
- 注册键口径: **AutogradCUDA**（CUDA 基键注册会覆盖该栈 autocast 粘合并
  致同键 redispatch 重入——RecursionError 实证）。

## 3. dispatch 证据链
注册 `aten::_sparse_mm@AutogradCUDA`; op 层拦截/回退/反向三段验证全绿
（intercepted_calls 见 test-report.md）。

## 4. 测试设计
三层覆盖要点: 非 BLOCK 整倍数维度（3072/5000/5120/4097/1023, #15a 教训）、
三 dtype、哨兵（确定性 + 输入敏感）、边界输入、反向对拍（vs fp32/CPU 参考）。

## 5. 黄金与精度
CPU 权威黄金（seed 可复现 + sha256 索引）; 官方 CPU ATen 语义对拍内建于
gen_golden; 真机校验结果见 accuracy.md。

## 6. 性能
短采样 + synchronize 口径; native/direct/reference 三方对照,
数字见 performance.md（可由 script/bench_perf.py 复现）。

## 7. 交付物
README / REPORT / PLATFORM / reports 四件套 / goldendata（spec+README,
data 不入库）/ script 三件套 / test 三层 / example 一键 / probes 取证。

## p800-kunlunxin 第二平台（issue #66, 2026-11-30）

- 前置取证（probes/p800_dense_sparse_probe.py, PR for issue #65 分支）:
  原生 CSR SpMM 全 dtype `cusparseCreate` 失败; 上游 FlagGems Triton
  kernel（519ea4f3, 安装版没有）慢 ~3× 且有编译失败/进程硬退出 → 按 issue
  「原生不可用 → 自建」分支处理, 实现与 thead-ppu 同构（index_add 组合）。
- 平台差异与改进: fp32 累加临时张量（`nnz×N`）在 Gowalla 规模下达 GB 量级 →
  p800 后端按元素数分块（默认每块 ≤ 64M fp32 元素 ≈ 256 MiB,
  `SPMM_P800_CHUNK_ELEMS` 可调; 0 = 不分块即 thead-ppu 行为）; 实测分块与
  不分块 diff=0。
- 平台事实修正: `torch.spmm is torch.mm` 在 p800 wheel 上为 False
  （thead-ppu 上为别名）——两平台均不注册 `torch.spmm`, 稠密行为保留。
- CSR 张量 dispatch key: p800 上为 `SparseCsrCUDA, …, AutogradCUDA`,
  AutogradCUDA 注册实测可拦截; SparseCsrCUDA 键注册被该组合遮蔽（实验记录）。
- Gowalla 真实训练入口: 公开 FlagScale 源检索不到 Gowalla/LightGCN 代码,
  容器无 FlagScale/数据——待台账方提供入口后补 C2; 本轮以同构训练步
  replica + 2 层 GCN consumer 交付 C1。
