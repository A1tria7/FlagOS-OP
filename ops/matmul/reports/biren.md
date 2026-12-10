# matmul 壁仞 Biren166M 平台报告

状态：**C1 PASS / FP32、BF16 支持 dtype 完整黄金及三层通过；
vLLM C2 受厂商运行时阻塞，非 Triton、FlagGems 或完整平台验收**

壁仞移植与复验：赵俊堯、张哲、张子煜、赵炳凯。

## 1. 环境

| 项 | 实际值 |
|---|---|
| 日期 | 2026-12-09 |
| 服务器 | `wz-server008` |
| 容器 | `tyanfeng-matmul-biren-c1-card3` / `tyanfeng-matmul-biren-c2` |
| 镜像 | `birensupa-pytorch:26.05...` / `birensupa-smartinfer-vllm:26.07.09...vllm0.21.0...` |
| 设备 | Biren166M，逻辑设备 `supa:0` |
| 可见卡 | 1 张，Bus `00000000:03:00.0` |
| 显存 | 65024 MB |
| Python | 3.10 |
| PyTorch | 2.8.0+cpu |
| torch_br | C1 `1.11.0.20800+br1xx`；C2 `1.8.7.20800+br1xx` |
| SUPA / Driver | 1.12 / 1.12.0 |
| Triton | C1 未安装；C2 安装 3.6.0，但没有可用 Biren backend |
| FlagGems | 当前运行时未安装 |

## 2. 设备与执行路径

- 设备类型是 `supa`，不是 `cuda` 或 `xpu`；
- dispatch key 为 `AutogradPrivateUse1`；
- C1/C2 均使用 A1 + `kernel/backends/biren.py` 厂商原生实现；
- `torch_br` 与 SDK 的 `br_generator` 共同注册 `supa` 设备；两者由
  `configs/devices/biren.yaml` 的运行时模块列表统一加载；
- FlagGems 未安装，Triton 没有可用后端，因此未声明二者通过。

因为通用 `mm/bmm` autograd 路径在部分形状上不可靠，Biren 后端使用
`torch.ops.supa.br_matmul_with_output` 作为计算原语。该接口已提示未来
迁移到 `br_fused_matmul_transpose`，属于后续维护项。

C2 镜像的 `torch_br 1.8.7` 会对融合 Linear 产生的 split-die 视图报
`SimplyMemCpyAsync`/`_matchExprByCostFunc` 错误；后端仅在这些已识别错误上
回退到同 dtype 的 ATen `mm/bmm` 原生分形态路径，不回退到 CPU。
2026-12-09 的 C1 最终精度、三层和 48 条性能复跑在 `1.11.0` 上完成；
C2 镜像的 `1.8.7` 上也做了一次支持 dtype 的 144/144 交叉复验。
11 月历史原始日志已在 `biren_evidence/`；12 月 9 日的复验日志与
性能 JSON 暂存在实测容器，等待后续连同 PR 一起整理入库。

torch-level 直调使用显式一阶 autograd 包装，反向复用同一形状规则计算
`dA`、`dB` 并归约广播维度；A1 再通过 `AutogradPrivateUse1` 接管
`aten::matmul`。空张量和零 K 不调用厂商 GEMM，避免读取零长度指针或
未定义内存。

## 3. 支持 dtype 完整精度矩阵

测试入口：`script/check_accuracy.py`。

覆盖：

- 24 种 shape × FP32/BF16 × 3 seed = 144 组；
- 2-D 非整 tile/regular 矩阵、向量点积、矩阵 × 向量、向量 × 矩阵；
- 批量矩阵、批量广播、非连续输入；
- 零 K、空 M/N/batch、零输入、大数、tiny 和 `K=1`；
- 每组前向、左输入梯度和右输入梯度；
- 直调及 A1 两条入口。

| 项目 | 结果 |
|---|---|
| platform backend 直调黄金 | 144/144 PASS |
| A1 黄金 | 144/144 PASS |
| A1 命中 | 144/144 |
| 最坏前向/双梯度相对误差 | 7.752e-3 |

FP16：

```text
STATUS_NOT_SUPPORTED:
For br10x, matmul input0 only support bf16 or fp32 or s8 or u8 now!
```

当前 Biren166M/BR10x 栈不支持 FP16 matmul，错误会以 `SIGABRT` 终止
进程，因此 FP16 在独立子进程中探测，并未记为通过。故完整范围是
FP32/BF16 `144/144`，不是三 dtype `216/216`。

## 4. 三层与应用消费者

| 层级 | 入口 | 结果 |
|---|---|---|
| 低层直调 | `check_accuracy.py --impl backend --profile biren --dtype float32 --dtype bfloat16` | 144/144 |
| A1 黄金 | `check_accuracy.py --impl a1-backend --profile biren --dtype float32 --dtype bfloat16` | 144/144，命中 144 次 |
| kernel | `test/kernel_level.py biren` | 48 项，确定性/输入敏感通过 |
| A1 op | `test/op_level.py biren` | 三种模式各 1 次；CPU 隔离通过 |
| framework | `test/framework_level.py biren` | 两次 matmul 命中；最大误差 `9.45e-5` |
| smoke | `test/biren_smoke.py` | 7 shape × FP32/BF16 直调 14/14；三种模式各 14 次命中 |

`biren_framework.py` 不使用 FlagGems GELU，改用 PyTorch GELU，并以
确定性 CPU 消费者作为输出和梯度基线；壁仞原生批量反向存在广播错误，
因此没有把故障的原生路径当作 A1 的正确性基线。

## 5. 明确边界

- FP16：BR10x 明确不支持，独立子进程退出码为 `-6`；
- 原生 1-D 向量：`torch.matmul` 报 matrix operands 至少 2-D，算子的
  形状整理路径覆盖该语义；
- Triton：C1 未安装；C2 虽安装 3.6.0，但没有可用 Biren backend；
- FlagGems：当前运行时 `find_spec("flag_gems")` 为 `None`，没有
  FlagGems 接入或共存证据；
- 原生批量反向：部分 broadcast shape 触发 BIREN SUDNN 广播错误，不计作
  通过，也没有作为 A1 的真实性判据。

边界探针：`test/biren_boundaries.py`。

## 6. 性能

当前 profile 登记平台 `backend` 性能入口；case ID 为兼容历史基线保留
`torch` 后缀。12 个非空 shape × FP32/BF16 ×
前后向共 48 条，每条独立进程、warmup 20、iters 100；48/48 成功、0 跳过，
计时前最大检查误差 `7.0e-3`。

| dtype | 方向 | 范围 ms | 中位数 ms |
|---|---|---:|---:|
| float32 | 前向 | 0.298–2.690 | 0.365 |
| float32 | 反向 | 0.715–5.471 | 0.800 |
| bfloat16 | 前向 | 0.283–2.420 | 0.350 |
| bfloat16 | 反向 | 0.683–5.006 | 0.772 |

BF16 `63×127 @ 127×65`：native `0.266696 ms`，direct
torch-level `0.380200 ms`，A1 `0.395256 ms`；A1 比直调多
`0.015056 ms`。2026-12-09 对原 48 条基线独立复跑，首次门禁为
1 FAIL / 12 WARN / 0 NEW；唯一 FAIL
`zero_input.float32.backward` 三次定向复测为
`0.974 / 0.980 / 0.980 ms`，最终为
**0 FAIL / 13 WARN / 0 NEW**。13 条 WARN 的涨幅为
`+20.2%` 至 `+26.8%`。该卡为共享设备，且未做 profiler 分解，
只登记回归波动，不声明优化收益。

基线、两轮 48 条原始 JSON、三次定向复测和比较报告位于
`biren_evidence/perf/`。

## 7. 复现

进入容器后：

```bash
source /usr/local/birensupa/br_container_tools/brsw_set_env.sh
cd /workspace/FlagOS-OP
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/test/biren_smoke.py
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/script/check_accuracy.py \
    --impl backend --profile biren --dtype float32 --dtype bfloat16
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/script/check_accuracy.py \
    --impl a1-backend --profile biren --dtype float32 --dtype bfloat16
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/test/op_level.py biren
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/test/biren_framework.py
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/test/biren_boundaries.py
```

原始日志见 [biren_evidence](biren_evidence/)。

## 8. 真实 vLLM C2

`biren-c2-vllm` 使用独立容器和固定随机权重 Llama/GPT-2 checkpoint。
Llama baseline、重复和 injected 三次生成曾完成 token/logprob 逐位一致，
但没有 matmul trace；原因确认为 `torch_br 1.8` 与 `vllm_br` 在设备初始化、
`SUPARMSNorm` 或 dummy sampler 预热上的厂商栈问题。Gemma3n 和 GPT-2
探针均保留失败日志。

该结果不记为 C2 通过。完整 C2 需要厂商修复后的 vLLM 镜像，随后使用同一
模型、权重、输入重跑 baseline/injected，并在 worker 模型阶段确认 matmul
实际命中。

## 9. 尚未完成

1. Biren Triton backend 及 kernel 级验证；
2. FlagGems 接入和共存验证；
3. FP16 等待 BR11x 或后续 SDK 支持；
4. 原生批量反向稳定性及厂商接口迁移；
5. 厂商运行时修复后的真实 vLLM C2。
