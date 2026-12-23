# P800 Matmul 集成复测

## #82 第一阶段 · 2026-12-22

在 #82 原始提交 `5476560` 的基础上，合入官方 main `79f1af2`，形成合并提交 `197ffa4`。
真机运行基于 `197ffa428f596fe07deb721b8416176f6f47ba46` 加未提交的注册和测试修改，
`working_tree_modified=true`。
[本轮真机记录](e2e_vllm_c2_p800-kunlunxin-gems5_pr82.json)保存源码、命令、生成窗口、
各次 worker 调用、token 序列和产物哈希。实测通过，整合版待维护者复审。

### 版本与复验范围

| 对象 | #35 已认可历史证据 | #82 本轮处理 |
|---|---|---|
| 来源 | [5558fb6b5b64d8a7d508d28b3fe749b6243ff8d9 最终验证](https://github.com/A1tria7/FlagOS-OP/blob/5558fb6b5b64d8a7d508d28b3fe749b6243ff8d9/ops/matmul/reports/final_validation_p800-kunlunxin-gems5.json) · [维护者意见](https://github.com/FLAG-OP/FlagOS-OP/pull/35#issuecomment-7549461769) | [整合审阅](https://github.com/FLAG-OP/FlagOS-OP/pull/82#issuecomment-7580281930) · [复核要求](https://github.com/FLAG-OP/FlagOS-OP/pull/82#issuecomment-7696532419) |
| 计算与黄金 | P800 动态 K、Torch 组合、FP32 参考、216 组规格及生成器 | 文件与 #35 一致。保留统一后端，复验前向和 dA、dB |
| 公共反向 | 共享 shape 和广播归约 | 整合版对非连续上游梯度先做 `contiguous()`，局部物化改变内部 stride，未修改调用方张量。数值验证通过，可能增加复制开销，未单独量化 |
| 注册 | CUDA / AutogradCUDA 已实测 | 多平台注册已变化，恢复逐键和实际启动检查，三种策略独立进程复验 |
| C2 | [历史 JSON](e2e_vllm_c2_p800-kunlunxin-gems5.json)，两个 worker 合计 24 次 | 公共注入、模型生成器及 runner 有变化，重新三轮生成，按真实记录计数 |
| 性能 | Gems 5 冻结门禁 10 OK、0 WARN、0 FAIL | 沿用历史结果，未重采或修改基线。Gems 4.2 的 4 FAIL、4 WARN 仅见[历史记录](performance.md) |

历史 C2 中的 9 份 SHA-256 均与 #35 最终提交一致。下表取前 12 位。
`5476560` 有 6 项与 #35 不同，合并后公共 `a1_aten_ops.py` 也变化，共 7 项。
本轮核对了新记录中的 16 项完整指纹和独立 Op 测试文件。

| 文件（算子内为相对路径） | #35 | #82 初版 | 合并 HEAD | 实测工作区 |
|---|---|---|---|---|
| register.py | 3f6489d6d9df | b3f1df646715 | b3f1df646715 | 6104ae8d03f0 |
| kernel/triton_level.py | e1beefc57985 | e1beefc57985 | e1beefc57985 | e1beefc57985 |
| kernel/_shape.py | 632456c3de9a | f8f279a57c80 | f8f279a57c80 | f8f279a57c80 |
| kernel/backends/p800_kunlunxin.py | e3e255bf73a1 | e3e255bf73a1 | e3e255bf73a1 | e3e255bf73a1 |
| test/real_model.py | f891d87deaad | 1fba26ee5569 | 1fba26ee5569 | 0e7c038df8cc |
| test/real_model_runner.py | 6ea8f401d664 | 9a03c2b26425 | 9a03c2b26425 | 9a03c2b26425 |
| test/prepare_c2_model.py | c497306eebf0 | d436421ec907 | d436421ec907 | d436421ec907 |
| injection/sitecustomize.py | 3a054d4b5df0 | 4fbc0a5e9079 | 944b3df490b6 | 944b3df490b6 |
| injection/a1_aten_ops.py | 86a447c1a6cd | 86a447c1a6cd | da916b6fa51d | da916b6fa51d |

### CPU 与 P800 真机

CPU 上运行 `python3 ops/matmul/example.py cpu`，验证真实 PyTorch 注册表、销毁恢复、
自动探测和显式选择、两种 P800 profile、旧 backend 参数及 C2 正反例。
硬件依赖在 CPU 测试中隔离。下表为设备实测。

P800 OAM，驱动 5.0.21.47，`xpu-smi` 表头显示 XPU-RT 5.0.21，
`xpu-smi -q` 显示 10.2，两种输出分别保留。`p800-kunlunxin-gems5` 环境检查
9 项一致。单卡使用物理 5（容器内 `cuda:1`），C2 使用物理 6、7。
曾在 4、5 和 0、1 组合上遇到原生引擎超时，原因未确认，未纳入成功轮次。

| 注册策略 | grad | no_grad | inference_mode |
|---|---|---|---|
| AutogradCUDA | 0 / 1 / 1 | 0 / 1 / 1 | 0 / 0 / 0 |
| CUDA | 1 / 0 / 1 | 1 / 0 / 1 | 1 / 0 / 1 |
| AutogradCUDA + CUDA | 0 / 1 / 1 | 0 / 1 / 1 | 1 / 0 / 1 |

每格依次为 CUDA 命中、AutogradCUDA 命中、实际前向 Triton 启动次数。
双键下 K=0 推理为 1 / 0 / 0，输出全零。双键普通输入前向、dA、dB 误差分别为
0.004049、0.003984、0.003185，单侧梯度通过。CUDA 单键反向复现
`aten::matmul_backward` 在 CPU backend 缺失的已知错误。CPU 隔离、注销恢复、
FlagGems GELU 共存通过。详见 JSON 的 `dispatch_validation`。

- Kernel 72 组及哨兵通过，最大误差 7.752e-3。C1 mini-attention 命中 12 次，
  前向、续写、梯度误差分别为 0.009524、0.005495、0.013274。
- 黄金 24 种形状 × FP32/FP16/BF16 × 3 种子，覆盖向量、矩阵、广播、空 batch、
  K=0/1/2、非连续和零 stride。triton、a1-triton、torch、backend、a1-backend
  各 216/216，最大误差均 7.752e-3，两个 A1 入口各命中 216 次。P800 默认 backend
  指向 Triton，torch 是组合实现。每项分别核对输出、dA、dB 与 CPU FP32 参考回转值，
  最大绝对差除以参考最大绝对值不超过 0.05，零参考按 FP32 1e-5、FP16/BF16 1e-2 判绝对差。
- C2 为 vLLM 0.20.2+empty、plugin-FL 0.2.0+g38e7dbc、固定随机权重 Gemma3n，
  seed 20261104、TP=2、BF16、eager。baseline_repeat 与 baseline 三组 token 一致，
  3072 个 logprob 最大差 0。injected 同样 3/3 一致，最大差 0.004652，阈值 0.05。
- 公共注入从 AutogradCUDA 注册并附加 CUDA。只统计生成窗口内返回成功的
  `Gemma3nAltUp.predict → aten::matmul → CUDA → triton` 调用。worker 2335、2336
  各 12 次，排除 driver 2240、预热和 profiling。BF16 输入
  `(T,256,4) @ (T,4,4)`，T=1、2、3、4、41。逐次 stride 和时间见
  `worker_model_calls`。这里统计模型路由，实际内核启动次数由独立 Op 测试记录。

### 2026-12-23 离线复核（北京时间）

使用原始 `injected.json`、`injected.log` 和完整 `hits.*.jsonl` 重放
`audit_hits()`。核对八份原始产物、摘要及修订前归档的 SHA-256，保留原始
`source_sha256`、提交、运行时间和输出。新增 `offline_audit` 记录复核时间、
前后源码及结果。本次未重新启动引擎。固定模型的 seed、配置和权重哈希与 #35 一致。

| 测试文件 | 真机运行时版本 | 离线复核时版本 |
|---|---|---|
| test/real_model.py | 0e7c038df8cc | d972d3dc4fc0 |
| test/compatibility.py（CPU 测试） | f6ac6a4384ae | 9ef7095b306e |
| test/op_level.py | c652cb85fc3a | bf443132869c |

24 条调用全部通过。按共享可见配置 `2,3` 检查逻辑设备，再按容器与宿主机 PCI
地址核对物理卡。2335 使用 `cuda:0` 对应物理 6，2336 使用 `cuda:1` 对应物理 7，
各 12 次。独立可见配置须向审计传入已核实的 `worker_device_maps`，按物理卡去重。
添加 `profiling` 帧或让两个 worker 共用同一逻辑卡的反例均被拒绝。

`dispatch_validation.runs` 按同一份 `gelu.log` 的原始行号归档。
`with_flaggems` 对应第 24 行，上下文内三种注册策略累计 11 次命中。
`after_flaggems` 对应第 25 行，退出后仅复验双键，累计 6 次。计数包含
K=0 和单侧梯度用例，不能等同于 Triton 启动数。

## #35 历史实测 · 2026-12-09

### 测试条件

2026-12-09 · `p800-kunlunxin-gems5` · P800 物理 XPU 5 · 节点
`/dev/xpu7` · `CUDA_VISIBLE_DEVICES=0,1` 下的 `cuda:1`。
PyTorch 2.9.0+cu129、XMLIR 1.0.0.1、Triton 3.0.0+f69a5406、
FlagGems 5.0.0。代码基于官方主线 `dd4aece` 与合并提交 `1fad187`。

### 精度与消费者

| 用例 | 结果 |
|---|---|
| Kernel | 72 组代表输入的前向、dA、dB 通过，最大误差 7.752e-3，确定性和输入敏感性哨兵通过 |
| 黄金 | 24 组输入 × 三 dtype × 三种子，共 216 组。Triton 直调、A1 和 Torch 组合各通过 216/216，最大误差均为 7.752e-3 |
| Op | 逐键矩阵见下表，CUDA/AutogradCUDA 同时注册时三种模式各命中 1 次，CPU 保持原生，注销后 P800 原生结果一致 |
| C1 | BF16 mini-attention 命中 12 次。归一化误差分别为前向 0.009524、续写 0.005495、梯度 0.013274 |

| 注册方式 | grad + requires_grad | no_grad | inference_mode |
|---|---:|---:|---:|
| AutogradCUDA | 1 | 1 | 0 |
| CUDA | 1 | 1 | 1 |
| AutogradCUDA + CUDA | 1 | 1 | 1 |

AutogradCUDA 路线核对了双输入梯度，双键策略还核对单侧梯度。CUDA 单键的前向命中，
反向调用 `aten::matmul_backward` 时报告 CPU backend 无对应实现。
三种注册策略分别在独立进程复测。双键还通过 FlagGems GELU 共存和
注销恢复测试。公共注入探针只在 marker 内记录一次 CUDA 推理命中。

原生黄金通过 207/216，空批维 `(0,7,17) @ (0,17,9)` 在三 dtype ×
三种子均触发 XMLIR `xblas_ops/bmm.cpp:256` error code 7。Triton 提前
构造空输出，九组及对应梯度均通过。BF16 K=1 探针对三 seed 各核对
秩一前向和矩阵向量的 dA，六组各运行 40 次，累计 240 次均在阈值内。

完整黄金覆盖 K=0/1/2、空维、批广播、非连续矩阵轴、零
stride 输入及非连续上游梯度。

[平台接口](../PLATFORM.md) · [PR readiness](pr-readiness.md)

### 真实 vLLM C2

2026-12-09 在同一 `p800-kunlunxin-gems5` 软件栈的物理卡 4、5 启动
vLLM 0.20.2+empty / vllm-plugin-FL 0.2.0+g38e7dbc。使用固定随机权重
`Gemma3nForCausalLM`，2 层 full attention，hidden size 256，head dim 64，
两张卡 TP=2，BF16，eager。三组固定 prompt 的 token 长度为 4、11、29，各贪心生成 4 个 token。

首次原生基线在 vLLM PyNCCL 的 `ncclCommInitRank` 报错。设置
`VLLM_DISABLE_PYNCCL=1` 并关闭 vLLM custom all-reduce 后，三轮引擎均启动并
完成生成。三轮都采用同一通信配置和 vendor attention。注入组通过公共
`injection/sitecustomize.py` 注册 CUDA 实现。

| 检查 | 结果 |
|---|---|
| baseline / baseline_repeat | 三组 token 一致，3072 个 logprob 最大差 0 |
| baseline / injected | 三组 token 一致，3072 个 logprob 最大差 0.004652，判定阈值 0.05 |
| 路由 | 实际生成窗口 worker PID 12418、12419 各 12 次，`Gemma3nAltUp.predict → aten::matmul → CUDA → Triton` |
| BF16 输入 | `(T,256,4) @ (T,4,4)`，`T∈{1,2,3,4,41}` |

结构化记录含模型文件哈希、启动参数、worker 的输入 shape/stride、软件
版本和源码哈希。原始引擎日志、完整 logprob 与命中分片保存在该次运行目录，
文件哈希收录在结构化记录。三轮生成时间分别为 1.840、0.193、1.519 秒，
其中包含独立新缓存下的首次执行开销。 [C2 实测记录](e2e_vllm_c2_p800-kunlunxin-gems5.json)

## #82 复测命令

先在宿主机用 `xpu-smi` 核对授权卡和负载。以下在 Gems 5 容器的 Git 仓库根目录执行。
示例设备编号对应本次两个容器的映射，换容器时按实际可见设备设置。
每个容器先执行公共环境段，再执行对应测试段。缓存和结果留在个人数据卷。

```bash
set -eo pipefail
prefix=/root/miniconda/envs/python310_torch29_cuda
export PATH="$prefix/bin:$PATH"
xml="$prefix/lib/python3.10/site-packages/torch_xmlir"
export LD_LIBRARY_PATH="$prefix/xcudart/lib:$xml:$xml/xre/so:$xml/xre/lib:$xml/../torch/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run=$(mktemp -d /work/m82.XXXXXXXX)
export TMPDIR="$run/tmp" XDG_CACHE_HOME="$run/cache" TRITON_CACHE_DIR="$run/triton"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR"
profile=p800-kunlunxin-gems5
git status --short
git rev-parse HEAD
```

单卡三层、独立注册和黄金复验

```bash
export CUDA_VISIBLE_DEVICES=0,1 MATMUL_TEST_DEVICE=cuda:1
python3 scripts/check_env.py --device "$profile"
python3 ops/matmul/example.py "$profile"
for key in AutogradCUDA CUDA AutogradCUDA+CUDA; do
  python3 ops/matmul/test/op_level.py "$profile" --registration "$key"
done
python3 ops/matmul/test/op_level.py "$profile" --with-flaggems
python3 ops/matmul/script/gen_golden.py --device cpu --out "$run/golden"
for impl in triton a1-triton torch backend a1-backend; do
  python3 ops/matmul/script/check_accuracy.py --profile "$profile" --impl "$impl" --golden "$run/golden"
done
```

双卡真实引擎复验，结果写入 `$run/c2/summary.json`，保留同目录的原始日志和分片

```bash
export CUDA_VISIBLE_DEVICES=2,3 MATMUL_TEST_DEVICE=cuda:1
export VLLM_PLUGINS=fl VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_PLATFORM=kunlunxin
export VLLM_DISABLE_PYNCCL=1 USE_FLAGGEMS=0 VLLM_FL_PREFER=vendor
export VLLM_FL_PER_OP='attention_backend=vendor;rms_norm=reference;rotary_embedding=reference'
python3 ops/matmul/test/prepare_c2_model.py --out "$run/model" --seed 20261104
python3 ops/matmul/test/real_model.py --model "$run/model" --profile "$profile" \
  --tensor-parallel-size 2 --dtype bfloat16 --out-dir "$run/c2" \
  --ipc-root "$run/ipc" --base-commit "$(git rev-parse HEAD)" --timeout 240
```
