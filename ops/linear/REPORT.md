# 算子总体报告: linear（aten::linear）

> 多平台交付: thead-ppu、Ascend910、P800-kunlunxin，以及新增的
> MLU590、Biren166M 后端。各平台结果独立记录；没有真机证据的平台明确
> 标为待复跑，不把 CPU 回归写成设备验收。

## 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · native 委托 | kernel/thead_ppu.py + kernel/torch_level.py | 原生委托（CUDA redispatch 下探厂商 addmm/mm; AutogradCUDA + 组合反向） | ✅ |
| ascend910 | A1 · native 组合 | kernel/ascend910.py | addmm/mm 组合 + 双键注册 | C2-routing-boundary |
| p800-kunlunxin | A1 · native 委托 | kernel/p800_kunlunxin.py | CUDA 基键组合分解 → 厂商 addmm/mm | C1 |
| mlu590 | A1 · 原生组合 | kernel/mlu590.py | mm/mv/dot + bias + 双键注册 | C1 兼容性通过；锁定环境待复验 |
| biren | A1 · 厂商 matmul | kernel/biren.py | SUPA 二维 matmul + bias + 双键注册 | C1 PASS（FP32/BF16）；C2 未做 |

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

## MLU590 平台记录（2026-12-22）

- 实现：`kernel/mlu590.py`，用 `mm`、`mv`、`dot` 和 bias 加法组合；
  底层矩阵乘仍在 MLU 原生实现上执行。
- 注册：`AutogradPrivateUse1 + PrivateUse1` 双键，训练和推理都实际命中。
- 真机三层：kernel/op/framework 全绿；`F.linear` 和推理模式命中，
  mini FFN 输出、续写和梯度相对误差均为 0。
- 真机黄金：FP32/FP16/BF16 146/146，最坏相对误差 `7.812e-3`。
- 真机性能：12 条记录全部完成，JSON 已归档。
- 环境：物理卡 3，镜像 `v26.04.0`，Python 3.12.3、torch 2.10.0+cpu、
  torch_mlu 1.32.2、Triton 3.4.0；低于 `mlu590.lock.yaml` 的正式锁定栈。
- 当前结论：**C1 兼容性通过；锁定环境待复验；C2 未做**。

[MLU 平台报告](reports/mlu590.md) · [性能 JSON](reports/perf_linear_mlu590.json)

## Biren166M 平台记录（2026-12-22）

- 实现：`kernel/biren.py`，封装 SUPA 二维矩阵乘，再由公共形状规则处理
  一维输入、ND 批维和 bias。
- 反向：Biren 专用二维矩阵乘计算输入、权重和 bias 梯度。
- 边界：BR10x 仅支持 FP32/BF16，不支持 FP16；触发厂商单次维度超过 8192
  的限制时自动按 8192 分块。Triton 无可用 backend，FlagGems 未安装。
- 真机三层：kernel/op/framework 全绿；`F.linear` 和双键推理模式命中，
  mini FFN 输出、续写和梯度相对误差均为 0。
- 真机黄金：FP32/BF16 97/97，最坏相对误差 `8.403e-3`。
- 真机性能：8 条记录全部完成，JSON 已归档；未做 C2。
- 当前结论：**支持 dtype 的 C1 PASS；C2 未做**。

[Biren 平台报告](reports/biren.md) · [性能 JSON](reports/perf_linear_biren.json)
