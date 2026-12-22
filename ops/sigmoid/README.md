# aten.sigmoid（昆仑芯 P800）

本目录交付昆仑芯 P800 FlagGems 5.0 的 `aten::sigmoid(Tensor self) -> Tensor` 推理前向，已完成 C1 小样例验证。A1 通过 `torch.library` 成对注册 `AutogradCUDA` 和 `CUDA`。默认走原生实现，显式指定 `impl="triton"` 才使用自研路径。注册后不保证训练梯度兼容性。

> wt-2026-11-09-sigmoid-p800

> 2026-12-12 当前状态：连续 `numel=255` 的无 mask 专用路径、CPU
> 回归、P800 三层测试、Triton 黄金 93/93 和 36 项性能矩阵均已完成。
> 真实 vLLM 已改为显式单卡 TP=1；`USE_FLAGGEMS=0` 对照可在 26.33 秒完成
> EngineCore 初始化，但首批生成 420 秒仍为 `0/2`，因此 C2 仍不标记为通过。

## 支持范围

| 维度 | 已验证范围 |
|---|---|
| 设备 | Kunlunxin P800，官方 FlagGems 5.0 软件锁 |
| dtype | 自研：float16、bfloat16、float32；原生回退：int32、int64、bool |
| shape | 0D～4D、空张量、边界尺寸、长尾和 Transformer 激活 |
| layout | contiguous、转置、步长切片、expand |
| 集成 | A1 注册和 C1 Transformer 门控样例已验证。真实 vLLM C2 基线超时，尚未完成双跑 |
| 范围外 | sigmoid_、sigmoid.out、sigmoid_backward、硬件级 XTC |

非 strided 或不在自研范围的 dtype 通过 ATen redispatch 保持原生行为。完整范围见 [reports/scope.md](reports/scope.md)。

## 实现结构

- `reference.py`：fp32 中间精度语义参考。
- `kernel/torch_level.py`：ATen 组合实现。
- `kernel/triton_level.py`：可移植 Triton 入口与原生回退。
- `kernel/backends/kunlunxin.py`：P800 `pointwise_dynamic` 与 CodeGenConfig。
- `register.py`：A1 注册、平台校验与调用计数。
- `test/`：kernel、op、C1 应用三层测试。
- `goldendata/`：19 个 shape、3 个核心 dtype、93 份黄金数据。
- `script/`：黄金、三方性能矩阵和 dispatch 测试。

## 复现

复现只使用仓库已提交的 `p800-kunlunxin-gems5`。目标容器映射宿主机
`/dev/xpu1`、`/dev/xpu2`，并设置两个可见设备变量为 `1,2`；XMLIR
逻辑顺序为物理 XPU 1 → `cuda:0`、物理 XPU 2 → `cuda:1`。算子层按
profile 使用 `cuda:1`。以下命令只在该逻辑设备上执行算子验证。卡号是历史映射示例，请在授权且可用的设备上运行。

```bash
export XPU_VISIBLE_DEVICES=1,2
export CUDA_VISIBLE_DEVICES=1,2
python scripts/check_env.py --device p800-kunlunxin-gems5
python ops/sigmoid/script/gen_golden.py --device cpu
python ops/sigmoid/script/check_accuracy.py \
  --impl triton --device p800-kunlunxin-gems5
python ops/sigmoid/example.py p800-kunlunxin-gems5
python ops/sigmoid/script/bench_matrix.py \
  --profile p800-kunlunxin-gems5 --warmup 20 --iters 100
python ops/sigmoid/script/bench_dispatch.py \
  --device p800-kunlunxin-gems5
```

### 可选的 C2 排查

单卡基线在 420 秒内未返回。恢复后再运行下列命令，将 `XPU_ID` 设为一张可用物理卡的编号。基线和注入组都对归一化 logits 调用 sigmoid，再分别使用原生和 Triton 实现。该等价消费者未验证训练，也不能证明模型自然调用了此算子。

```bash
python ops/sigmoid/script/c2_real_vllm.py \
  --profile p800-kunlunxin-gems5 --visible-devices "${XPU_ID:?set XPU_ID}" \
  --tensor-parallel-size 1 --logical-device cuda:0 --seed 20260823 --use-flaggems 0
```

## 当前结论

- 当前 PR：200 项 CPU 单测和证据检查通过；P800 kernel 75 例、A1 9 次命中、C1 三种 dtype、Triton 黄金 93/93 均通过。
- 当前性能矩阵 36/36 已采集，自研/原生为 `1.198–5.736×`，12 个组合均未超过原生；A1 dispatch 增量为 `4.714 μs`（8.6%）。
- 原 TP=2/NCCL 阻塞已通过显式单卡 TP=1 绕开；`USE_FLAGGEMS=0` 对照完成 EngineCore 初始化和 prompt 渲染，但 baseline 生成 420 秒仍为 `0/2`，未进入 sigmoid 注入阶段。
- C2 现在会记录并校验物理可见卡、逻辑设备、TP、seed 和 `USE_FLAGGEMS`，避免 baseline/injected 配置漂移。
- 当前代码不宣称已完成 C2 验收或获得普遍加速。可复核材料见 [当前验收材料](evidence/p800-current-validation-2026-11-27/ANALYSIS.md)、[TP=2 环境故障材料](evidence/p800-runtime-failure-2026-11-27/ANALYSIS.md)、[TP=1/FlagGems 开启记录](evidence/p800-tp1-c2-timeout-2026-12-11/ANALYSIS.md) 和 [TP=1/FlagGems 关闭对照](evidence/p800-tp1-usefg0-card3-2026-12-12/ANALYSIS.md)。

## 交付自查

- [x] reference、三级状态、A1 注册和包化入口齐备。
- [x] 修改后的三层、Triton 黄金和 dtype/shape/layout/special 矩阵已在 P800 复测通过。
- [x] 修改后的三方性能矩阵与 dispatch 已采集并提交原始证据；默认路由因无加速保持 native。
- [x] catalog 和生成索引已更新；中央性能入口仅保留历史 `NEW` 记录，不视为回归门禁通过。
- [x] 开发、测试、精度、性能和应用范围报告已填写，并区分历史基线与当前复测状态。
- 本次按 P800 推理前向 C1 交付。硬件级实现和反向不在范围内，真实 vLLM C2 的超时另行排查。
