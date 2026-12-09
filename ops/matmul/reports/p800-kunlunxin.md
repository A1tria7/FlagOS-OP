# P800 Matmul 集成复测

## 测试条件

2026-12-09 · `p800-kunlunxin-gems5` · P800 物理 XPU 5 · 节点
`/dev/xpu7` · `CUDA_VISIBLE_DEVICES=0,1` 下的 `cuda:1`。
PyTorch 2.9.0+cu129、XMLIR 1.0.0.1、Triton 3.0.0+f69a5406、
FlagGems 5.0.0。代码基于官方主线 `dd4aece` 与合并提交 `1fad187`。

## 精度与消费者

| 用例 | 结果 |
|---|---|
| Kernel | 72 组代表输入的前向、dA、dB 通过，最大误差 7.752e-3，确定性和输入敏感性哨兵通过 |
| 黄金 | 24 组输入 × 三 dtype × 三种子，共 216 组。Triton 直调、A1 和 Torch 组合各通过 216/216，最大误差均为 7.752e-3 |
| Op | 三种执行模式逐键命中及 Triton launch 已复核，CPU 保持原生，注销后 P800 原生结果一致 |
| C1 | BF16 mini-attention 命中 12 次。归一化误差分别为前向 0.009524、续写 0.005495、梯度 0.013274 |

### 逐键分发复测

在干净源码提交 `b0f581b61aa4d0d55a224c643d80df8793911a68` 上复测。
每格按 **CUDA 注册命中 / AutogradCUDA 注册命中 / Triton 前向 launch**
填写。测试分别观测进入注册回调和实际发起 kernel 的事件，读取结果前同步设备。

| 注册方式 | grad + requires_grad | no_grad | inference_mode |
|---|---:|---:|---:|
| AutogradCUDA | 0 / 1 / 1 | 0 / 1 / 1 | 0 / 0 / 0 |
| CUDA | 1 / 0 / 1 | 1 / 0 / 1 | 1 / 0 / 1 |
| AutogradCUDA + CUDA | 0 / 1 / 1 | 0 / 1 / 1 | 1 / 0 / 1 |

三种策略的前向输出均通过精度校验。双键策略的最大前向误差为 `0.004049`，
两侧梯度误差为 `0.003984` 和 `0.003185`，单侧梯度也通过。CUDA 单键的
前向通过，反向调用 `aten::matmul_backward` 报告 CPU backend 无对应实现。
双键的 K=0 推理记录为 **1 / 0 / 0**，输出为全零。

三种注册策略分别在独立进程执行。此前双键通过 FlagGems GELU 共存和
注销恢复测试。公共注入探针在 marker 内记录一次 CUDA 推理命中。
[逐键实测记录](final_validation_p800-kunlunxin-gems5.json)

```bash
for route in AutogradCUDA CUDA AutogradCUDA+CUDA; do
  CUDA_VISIBLE_DEVICES=0,1 MATMUL_TEST_DEVICE=cuda:1 \
    python ops/matmul/test/op_level.py p800-kunlunxin-gems5 --registration "$route"
done
```

原生黄金通过 207/216，空批维 `(0,7,17) @ (0,17,9)` 在三 dtype ×
三种子均触发 XMLIR `xblas_ops/bmm.cpp:256` error code 7。Triton 提前
构造空输出，九组及对应梯度均通过。BF16 K=1 探针对三 seed 各核对
秩一前向和矩阵向量的 dA，六组各运行 40 次，累计 240 次均在阈值内。

完整黄金覆盖 K=0/1/2、空维、批广播、非连续矩阵轴、零
stride 输入及非连续上游梯度。

```bash
python scripts/check_env.py --device p800-kunlunxin-gems5
python ops/matmul/example.py p800-kunlunxin-gems5
python ops/matmul/script/gen_golden.py --device cpu --out /path/to/golden
python ops/matmul/script/check_accuracy.py --impl triton --profile p800-kunlunxin-gems5 --golden /path/to/golden
python ops/matmul/script/check_accuracy.py --impl a1-triton --profile p800-kunlunxin-gems5 --golden /path/to/golden
```

[平台接口](../PLATFORM.md) · [PR readiness](pr-readiness.md)

## 真实 vLLM C2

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

```bash
python ops/matmul/test/prepare_c2_model.py --out /path/to/gemma3n-fixed --seed 20261104
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
VLLM_PLUGINS=fl VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_PLATFORM=kunlunxin \
VLLM_DISABLE_PYNCCL=1 USE_FLAGGEMS=0 VLLM_FL_PREFER=vendor \
VLLM_FL_PER_OP='attention_backend=vendor;rms_norm=reference;rotary_embedding=reference' \
python ops/matmul/test/real_model.py --model /path/to/gemma3n-fixed \
    --profile p800-kunlunxin-gems5 --tensor-parallel-size 2 --dtype bfloat16 \
    --out-dir /path/to/c2-results --ipc-root /path/to/ipc --base-commit 1fad187
```

结构化记录含模型文件哈希、启动参数、worker 的输入 shape/stride、软件
版本和源码哈希。原始引擎日志、完整 logprob 与命中分片保存在该次运行目录，
文件哈希收录在结构化记录。三轮生成时间分别为 1.840、0.193、1.519 秒，
其中包含独立新缓存下的首次执行开销。 [C2 实测记录](e2e_vllm_c2_p800-kunlunxin-gems5.json)

最终验证所用源码与 C2 证据中的全部 9 项仓库源码 SHA256 一致。
C2 状态为待维护者审阅。[最终源码核验](final_validation_p800-kunlunxin-gems5.json)
