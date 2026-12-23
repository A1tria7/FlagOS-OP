# 平台绑定清单（Platform Binding）— Matmul

## thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 分形态组合反向） |
| 反向覆盖 | 2D@2D / ND@2D / 2D@ND(广播) / ND@ND 同批 / 批广播求和还原 / 1D reshape |
| Triton GEMM | 不自研——PPU `tl.dot` 精度降级（64³ rel≈7e-4, sdpa §3c）, GEMM 是厂商库强项 |
| 公共目录 | PR #35（P800）/ PR #53（MLU590）在途, 合入按 MERGE.md 七步; PPU 范围不互相推广 |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身 → 基键口径使用 `matmul_ppu_direct`:
  按 ATen LinearAlgebra::_matmul_impl 逐条复刻内核分派
  （`_matmul_route`: 1D×1D→dot / 2D×1D→mv / 1D×2D→unsqueeze(0).mm().squeeze_
  / 2D×2D→mm / should_fold 折叠（含 transpose 向、梯度内存优化分支、
  连续性检查）→ mm/mv / 其余广播 → expand+reshape+bmm）。
- **逐位一致实证**: CPU 单测 15 形态矩阵逐位对拍 torch.matmul
  （tests/unit/test_dense_direct_route_cpu.py, CI 常驻）; 本栈真机 2D/3D/
  广播批逐位一致。
- **引擎消费口径**: vLLM 引擎前向（tiny-Llama/tiny-GPT-2）不自然调用
  aten::matmul（注意力经 vendor 后端路由, 线性层走 aten::linear 的
  addmm/mm 分解）→ C2 证据为**引擎内定向消费探针**（A1_ENGINE_PROBE_OPS,
  与 sdpa_math grad probe 同款进程内探针先例）: 真实激活形态、
  baseline/injected 逐位对照; 模型前向消费待具备手工 attention 的
  consumer 模型（如目标模型接入）后补跑。
- **边界**: dot/mv/mm/bmm 均非本批交付集——基键直调无族内交叉计数;
  生产注册仍 AutogradCUDA。

## ascend910 / ascend910-c2-vllm

| 绑定项 | 实现与边界 |
|---|---|
| 后端 | `kernel/backends/ascend910.py`，复用 `common/ascend_dense.py` |
| runtime | `torch_npu`，设备 `npu:0` |
| 注册 key | `AutogradPrivateUse1` + `PrivateUse1` 双键 |
| 输入 | Ascend NPU 上的 FP32/FP16/BF16，dot/mv/mm/bmm 组合 |
| 精度 | 30/30，最坏相对误差 `7.353e-3` |
| 三层 | kernel/op/framework 通过，三种执行模式命中 |
| C2 | `C2-routing-boundary`；双模型 token 一致，生成窗口无自然 matmul 消费点 |
| 证据 | [探针报告](../../probes/ascend910_dense_p0_report.md) · [性能](reports/perf_matmul_ascend910.json) |


## p800-kunlunxin-gems5

| 绑定项 | 实现与边界 |
|---|---|
| 后端 | `kernel/backends/p800_kunlunxin.py`，XMLIR 与 FlagGems vendor 守卫 |
| 生产注册 | `AutogradCUDA` 处理有梯度和普通 no_grad，配套 `CUDA` 覆盖 inference_mode |
| 单键诊断 | `include_inference=False` 可只注册 AutogradCUDA。单独注册 CUDA 时三种模式前向均命中，当前 XMLIR 的 `aten::matmul_backward` 缺少 CPU 实现，不用于训练 |
| C2 | 公共注入传入 `AutogradCUDA`，默认附加 `inference_key_for_backend("p800_kunlunxin")` 返回的 `CUDA`。只认生成窗口内两个 worker 的 `CUDA → triton` 模型调用 |
| 输入 | 同设备、同 dtype 的 strided FP32/FP16/BF16，向量、矩阵、批维广播 |
| 反向 | 显式一阶反向，按输入形状归约广播维，支持其中一侧需要梯度 |
| 特殊形态 | K=0 与空输出直接构造，矩阵轴零 stride 实化，非连续输入通过 stride 参数计算 |
| 编译 | 保留动态 K 的 BF16 K=1 修复和原 32³ tile |
| 回退 | 不支持的输入走不同名的 ATen 组合，只计入口命中。C2 trace 记录成功返回的后端调用。Op 测试独立统计前向 Triton 启动，例如 K=0 有一次 CUDA 命中、零次启动 |
| 精度边界 | Triton 自定义反向支持一阶梯度，各软件 profile 分别实测登记 |

[实测记录](reports/p800-kunlunxin.md) · [K=1 根因](reports/k1_root_cause.md)

## mlu590

| 绑定项 | 实现与边界 |
|---|---|
| 后端 | `kernel/backends/mlu590.py` 使用 Triton dot 与公共解析反向，候选使用 `torch.mlu.device` |
| runtime | `torch_mlu`，单卡可见，逻辑设备 `mlu:0` |
| 实际派发 | grad/no_grad 为 `AutogradPrivateUse1`，inference_mode 为 `PrivateUse1` |
| 输入 | 同设备、同 dtype 的 FP32/FP16/BF16，含向量、广播、零 K、空 shape |
| 精度与三层 | v02 直调、A1、原生各 216/216，三层通过。v04 候选三模式启动 3/1/1 次，回退均为 0 |
| 性能 | 同栈 143 OK、1 WARN，定向复测 2 OK。历史归档缺少 72 条 backend ID |
| 环境差异 | 算子软件匹配 mlu590 锁，驱动与 CNMON 为 6.5.52。独立 cambricon-matmul-c2 环境的真实生成已试跑，C2 待核 |

[平台记录](reports/cambricon.md) · [原始证据](reports/cambricon_evidence/)

## biren / biren-c2-vllm

| 绑定项 | 实现与边界 |
|---|---|
| 后端 | `kernel/backends/biren.py` 封装 SUPA 二维 matmul |
| runtime | `torch_br` + `br_generator`，设备 `supa:0` |
| 注册 key | `AutogradPrivateUse1`；推理注册 `PrivateUse1` |
| 输入 | FP32/BF16；向量、批量、广播、非连续、零 K、空 shape |
| 反向 | 公共形状规则 + Biren 零 stride 梯度连续化 |
| 精度 | 统一黄金支持 dtype 直调/A1 各 144/144，A1 命中 144 次 |
| 三层 | kernel 48/48，op 三模式各 1，framework 两次 matmul 命中 |
| 性能 | 12 月 23 日完整复采 47 OK / 1 WARN / 0 FAIL / 0 NEW，定向 3 轮均 OK |
| FP16 | BR10x 明确不支持 |
| Triton | 3.6 已安装，但无可用 Biren driver |
| FlagGems | 未安装 |
| C2 | 独立 `biren-c2-vllm` 栈，三组相同布局适配。Gemma3n BF16 TP=1 真实生成，正确性 8 次、计时 40 次，零回退，待复审 |

[平台记录](reports/biren.md) · [原始证据](reports/biren_evidence/)
