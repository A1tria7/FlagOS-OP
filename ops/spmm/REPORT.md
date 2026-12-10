# 算子总体报告: spmm（aten::_sparse_mm）

> 交付批次: issue #57（平头哥真武 810E, 2026-11-25/26）· issue #66（昆仑芯 P800, 2026-11-30）
> 设备: PPU-ZW810E（卡 6）· Kunlunxin P800 OAM（物理 XPU2, xpu-smi 空闲确认）
> 环境: thead-ppu 侧 flagos-ppu-wt-dev 基座; p800 侧 `flagos-p800-gems5-vllm0202-dev`
> （torch 2.9.0+cu129 / torch_xmlir 1.0.0.1 / FlagGems 5.0.0, check_env 9/9）
> 本页是验证矩阵汇总; 使用入口见 README, 平台绑定见 PLATFORM, 实验数据在 reports/。

## 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · index_add 组合自建 | kernel/thead_ppu.py + kernel/torch_level.py | index_add 组合自建（COO gather + fp32 累加; COO 组合反向） | ✅ |
| p800-kunlunxin | A1 · index_add 组合自建 + fp32 累加分块 | kernel/p800_kunlunxin.py + kernel/platform.py | index_add 组合自建（fp32 累加分块, `SPMM_P800_CHUNK_ELEMS`; COO 组合反向） | ✅ |

## 验证矩阵

### thead-ppu（2026-11-25/26, 真机 卡 6）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py thead-ppu` | ✅ |
| op 层 | `test/op_level.py thead-ppu` | ✅ |
| 应用层 | `test/framework_level.py thead-ppu` | ✅ |
| 黄金 | `script/check_accuracy.py` | native: spmm: native @ cuda:6 24 / 24 PASS, worst=9.533e-04 |
| 性能 | `script/bench_perf.py` | 见 [reports/performance.md](reports/performance.md) |

### p800-kunlunxin-gems5（2026-11-30, 真机物理 XPU2）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py p800-kunlunxin` | ✅ max_err 1.95e-3（bf16 档内）; 分块 vs 不分块 diff=0 |
| op 层 | `test/op_level.py p800-kunlunxin` | ✅ 拦截 5 次; 稠密 mm 不受扰; inference_mode 边界如实记录（穿透调用抛 cusparseCreate 错） |
| 应用层 | `test/framework_level.py p800-kunlunxin` | ✅ 2 层 GCN consumer: out/grad diff 0.0, 注入 10 次 |
| Gowalla replica | `script/gowalla_replica.py --mode baseline / injected` | ✅ loss 轨迹逐值一致; 复审后步时 134.3 / 137.9 / 137.6 ms（baseline / 分块 / 不分块）; 峰值 827.7 / 812.7 / 831.6 MiB；详细数据见 `reports/test-report.md` |
| 黄金 | `script/check_accuracy.py --profile p800-kunlunxin` | spmm: native @ cuda:1 24 / 24 PASS, worst=3.906e-03 |
| 性能 | `script/bench_perf.py --profile p800-kunlunxin` | native 全 dtype 失败（cusparseCreate）; index_add 见 [reports/performance.md](reports/performance.md) |

## 证据等级

- 当前: **C1**（framework 层 mini consumer 基线/注入双跑, 恒等/梯度对拍;
  mini consumer 只能支撑 C1——docs/testing.md 证据等级表）。
- **C2 补充验证（2026-11-28, thead-ppu-c2 锁定栈 torch 2.11.0）**: 三层
  全绿复跑（kernel/op/framework 3/3 PASS; baseline_calls=0 /
  injected_calls=10; out_diff 2.2e-8, grad_diff ~1e-11, 2 层 GCN
  consumer）——交付路径在目标镜像大版本（2.10→2.11）下行为一致。
  C2 栈上原生 CSR SpMM 缺口同步复现（隔离探针 C++ abort rc=-6, 原始
  JSON 见 PR #61 分支 probes/out/thead_dense_p0_probe_full_c2stack_
  2026-11-28.json）。
- **C2（Gowalla 真实训练双跑）**: 待训练环境。执行清单见
  [gowalla-c2-runbook.md](reports/gowalla-c2-runbook.md)（调用点映射/
  环境/双跑步骤/判卷口径/采集清单; Torch-FL + FlagScale 训练栈不在
  当前容器——2026-11-28 核实 `torch_fl`/`flagscale` 均缺席）;
  按验收标准 C2 合并门禁清单执行, 完成前不写「C2 成立」。

## 遗留与边界

- inference_mode 下注册零命中（known-issues #19.3, Autograd* 键通病）——
  如实登记为平台边界, 不影响 grad/no_grad 口径拦截。
- 平台分化与绑定结论逐条见 [PLATFORM.md](PLATFORM.md)。


## Ascend 910 平台记录（issue #74, 2026-12-08）

- 实现: index_add 组合自建（`kernel/ascend910.py`; searchsorted 行展开 +
  fp32 累加分块），原生 CSR/COO SpMM 真机不可用。
- 三层验证: kernel/op/framework ✅；黄金 24/24 PASS（worst 3.906e-3）；
  2 层 GCN consumer out/grad diff 0.0，注入 10 次。
- 训练步闭环（Gowalla 形态 16384×64, 10 步，修订 SHA `86f67b4`）:
  loss_rel=0，dW_rel 1.38e-2，grad_rel 8.4e-7，update PASS；步时
  75.2ms vs 历史 index_add 回退 693.1ms；分块峰值 646.5MB（不分块
  2756.0MB），phase_assert 全真。
- 缺件: ops-sparse arch22 原实现/缓存插件仓库与 commit、910C Gowalla
  历史报告、FlagScale+Torch-FL 训练入口——详见 `reports/ascend910.md §5`。
- 证据等级: catalog ascend 记录 C1（complete-pending-review）。
