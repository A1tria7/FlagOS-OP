# P800 Matmul 平台验证

## 1. 环境与平台边界

| 项目 | 实测配置 |
|---|---|
| 日期与 profile | 2026-12-09（本地时区），`p800-kunlunxin-gems5` |
| 设备映射 | `CUDA_VISIBLE_DEVICES=0,1`。单卡用物理 XPU 5（`/dev/xpu7`、逻辑 `cuda:1`），C2 另用物理 XPU 4（`/dev/xpu4`、逻辑 `cuda:0`） |
| 主机驱动与固件 | 5.0.21.47、1.0.2.51.2.9 |
| 软件 | Python 3.10.18、PyTorch 2.9.0+cu129、XMLIR 1.0.0.1、Triton 3.0.0+f69a5406、FlagGems 5.0.0 |
| 栈特点 | XMLIR 使用 CUDA 兼容接口，生产后端用厂商守卫识别。CUDA 单键用于推理，训练采用双键注册 |

同设备 strided FP32、FP16、BF16 走 P800 Triton，矩阵轴零 stride 在 dot 前实化。空输出或 K=0 由入口构造。原生空批维受 XMLIR BMM 边界限制。 [平台绑定](../PLATFORM.md) · [K=1 根因](k1_root_cause.md) · [精度分册](accuracy.md) · [性能分册](performance.md)

## 2. CUDA 与 AutogradCUDA 逐键实测

2026-12-09 在干净源码提交 `b0f581b61aa4d0d55a224c643d80df8793911a68` 上运行。每格为 **CUDA 注册命中 / AutogradCUDA 注册命中 / Triton 前向 launch**。三种策略各用独立进程，统计分别取自注册回调及实际 launch，读取结果前同步设备。

| 注册方式 | grad + requires_grad | no_grad | inference_mode |
|---|---:|---:|---:|
| AutogradCUDA | 0 / 1 / 1 | 0 / 1 / 1 | 0 / 0 / 0 |
| CUDA | 1 / 0 / 1 | 1 / 0 / 1 | 1 / 0 / 1 |
| AutogradCUDA + CUDA | 0 / 1 / 1 | 0 / 1 / 1 | 1 / 0 / 1 |

三种策略的前向均通过。双键最大前向误差 `0.004049`，双侧梯度误差 `0.003984`、`0.003185`，单侧梯度通过。CUDA 单键训练在求导时触发 `aten::matmul_backward` 后端错误。双键 K=0 推理的记录为 `1 / 0 / 0`，输出为全零。CPU 隔离及注销恢复通过。早期双键实验还验证了与 FlagGems GELU 共存，公共注入探针在 marker 内记录一次 CUDA 推理命中。 [结构化实测记录](final_validation_p800-kunlunxin-gems5.json)

从仓库根目录执行。

```bash
python3 scripts/check_env.py --device p800-kunlunxin-gems5
for route in AutogradCUDA CUDA AutogradCUDA+CUDA; do
  CUDA_VISIBLE_DEVICES=0,1 MATMUL_TEST_DEVICE=cuda:1 \
    python3 ops/matmul/test/op_level.py p800-kunlunxin-gems5 --registration "$route"
done
```

## 3. 应用消费证据

C1 使用 BF16 mini-attention，PyTorch 2.9.0+cu129，profile 为 `p800-kunlunxin-gems5`。2026-12-09 在 `1fad187` 上的集成工作树采集，注入命中 12 次，前向、续写、梯度误差分别为 `0.009524`、`0.005495`、`0.013274`。C1 判定 `PASS`。 [消费者入口](../test/framework_level.py)

### C2 真实 vLLM

| 项目 | 实测配置与结果 |
|---|---|
| consumer_type / 证据级别 | `vllm-enginecore` / C2，评审状态 `PARTIAL`（`complete-pending-review`） |
| 引擎与源码 | vLLM 0.20.2+empty、vllm-plugin-FL 0.2.0+g38e7dbc、Transformers 4.57.6。2026-12-09 在 `1fad187` 上的实测源码快照采集，9 项仓库源码哈希与 `b0f581b` 匹配 |
| 模型 | 固定随机权重 `Gemma3nForCausalLM`，2 层 full attention，hidden size 256，head dim 64。BF16、TP=2、eager |
| 输入与采样 | 固定 prompt 长度 4、11、29，各贪心生成 4 个 token |
| 重复基线 | 3/3 请求 token 一致，3072 个 logprob 最大差 0 |
| 基线与注入 | 3/3 请求 token 一致，3072 个 logprob 最大绝对差 `0.004652`，本轮阈值 `0.05` |
| 路由 | 生成窗口内 PID 12418、12419 各 12 次 `Gemma3nAltUp.predict → aten::matmul → CUDA → Triton` |
| 命中形状 | `(T,256,4) @ (T,4,4)`，`T∈{1,2,3,4,41}` |

首次原生基线在 `ncclCommInitRank` 失败。复测使用 `VLLM_DISABLE_PYNCCL=1`、关闭 vLLM custom all-reduce，并在三轮采用相同通信设置和 vendor attention。注入组由公共 `injection/sitecustomize.py` 注册 CUDA 路径。计数按 worker PID 和生成窗口核验。三轮生成时间分别为 1.840、0.193、1.519 秒，包含独立新缓存下的首次执行开销。

[真实引擎记录、权重及源码哈希](e2e_vllm_c2_p800-kunlunxin-gems5.json) · [C2 源码核验](final_validation_p800-kunlunxin-gems5.json)

从仓库根目录运行，`--out-dir` 指向新目录。运行目录保存引擎日志、完整 logprob 和 PID 分片，历史文件哈希见结构化记录。

```bash
python3 ops/matmul/test/prepare_c2_model.py --out /path/to/gemma3n-fixed --seed 20261104
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
VLLM_PLUGINS=fl VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_PLATFORM=kunlunxin \
VLLM_DISABLE_PYNCCL=1 USE_FLAGGEMS=0 VLLM_FL_PREFER=vendor \
VLLM_FL_PER_OP='attention_backend=vendor;rms_norm=reference;rotary_embedding=reference' \
python3 ops/matmul/test/real_model.py --model /path/to/gemma3n-fixed \
  --profile p800-kunlunxin-gems5 --tensor-parallel-size 2 --dtype bfloat16 \
  --out-dir /path/to/c2-results --ipc-root /path/to/ipc --base-commit "$(git rev-parse HEAD)"
```
