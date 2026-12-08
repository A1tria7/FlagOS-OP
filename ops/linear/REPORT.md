# 算子总体报告: linear（aten::linear）

> 交付批次: issue #55（平头哥真武 810E, P0/P1-1124 台账）· 2026-11-25/26
> 设备: PPU-ZW810E（真武 810E, 卡 6, ppu-smi 空闲确认） · 环境: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 本页是验证矩阵汇总; 使用入口见 README, 平台绑定见 PLATFORM, 实验数据在 reports/。

## 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · native 委托 | kernel/thead_ppu.py + kernel/torch_level.py | 原生委托（CUDA redispatch 下探厂商 addmm/mm; AutogradCUDA + 组合反向） | ✅ |

## 验证矩阵（2026-11-25/26, 真机 卡 6）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py thead-ppu` | ✅ |
| op 层 | `test/op_level.py thead-ppu` | ✅ |
| 应用层 | `test/framework_level.py thead-ppu` | ✅ |
| 黄金 | `script/check_accuracy.py` | native: [linear:native@cuda:6] 146/146 PASS, worst_rel=7.752e-03 |
| 性能 | `script/bench_perf.py` | 见 [reports/performance.md](reports/performance.md) |

## 证据等级

- 当前: **C2**（真实 vLLM EngineCore 双跑 2026-11-28, thead-ppu-c2
  锁定栈 flagrelease_ppu_vllm024_gems_540:1012, check_env OK; A1 基键
  CUDA 直调注入——inference_mode 下 AutogradCUDA 零命中
  （known-issues #19.3）, 基键直调机制见 kernel/*_ppu_direct 与
  PLATFORM.md）。
- C2 证据: `reports/e2e_vllm_c2_thead-ppu-c2.json`（双 consumer:
  tiny-Llama + tiny-GPT-2; 注入前后 token 逐位一致; 引擎前向命中
  （**累计**）tiny-Llama 171 + tiny-GPT-2 171——生成窗口各 153 +
  warmup/收尾各 18, 按 PID×窗口三段归因, 证据 JSON 双口径字段在案;
  采集脚本 `scripts/dense_c2_collect.py`）。

## 遗留与边界

- inference_mode 下注册零命中（known-issues #19.3, Autograd* 键通病）——
  如实登记为平台边界, 不影响 grad/no_grad 口径拦截。
- 平台分化与绑定结论逐条见 [PLATFORM.md](PLATFORM.md)。


## Ascend 910 平台记录（issue #72, 2026-12-08）

- 实现: ATen 原生组合分解（addmm/mm）；注册双键 `AutogradPrivateUse1 + PrivateUse1`。
- 验证: kernel/op/framework 三层 ✅；黄金 146/146 PASS, worst_rel 7.812e-03；
  非连续 / 2D/3D / bias / 1D 输入均核对。
- 应用层: C2：SmolLM2 生成命中 2057 / GPT-2 153（baseline/injected token 逐位一致；两模型
  SmolLM2-135M + tiny GPT-2）。
- 性能: fp16 1024×4096: A1 0.129ms ≈ 原生 0.127ms（逐位一致）（短采样 + 同步；明细 `reports/perf_linear_ascend910.json`）。
- 证据等级: 见 `ops/catalog.yaml` 的 ascend 记录（complete-pending-review）；
  原始证据与边界: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)。
