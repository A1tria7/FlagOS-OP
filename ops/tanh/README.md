# aten.tanh

昆仑芯 P800（FlagGems 5.0 / XMLIR）上的 `aten::tanh(Tensor self) -> Tensor`
A1 实现。当前交付证据等级为 C1；其他五个平台仅列入后续迁移计划，不能把
P800 结果外推为跨平台结论。

## 支持范围

| 项目 | 当前范围 |
|---|---|
| 平台 | `p800-kunlunxin-gems5` |
| 设备表示 | XMLIR 暴露为 CUDA 张量 |
| 自研计算 dtype | float16 / bfloat16 / float32 |
| shape | 标量、空张量、1～256 边界、非 BLOCK 整倍数、多维应用形状 |
| 布局 | strided；非连续输入先连续化，输出保持逻辑 shape |
| 其他 dtype | 通过 ATen redispatch 保持原生语义 |
| autograd | 自定义 `torch.autograd.Function`，反向为 `dy * (1-y²)` |

## 实现

- `kernel/backends/kunlunxin.py`：FlagGems `pointwise_dynamic` 通用路径；
- `kernel/triton_level.py`：P800 1～256 元素专用无 mask 路径，采用下标钳制、
  256 lane 扩展输出和最终裁剪；
- 不调用当前 P800 的 tanh shim，使用稳定指数式并保留 `-0.0`；
- 小张量 bf16 反向使用 fp32 ATen 组合，规避 XMLIR 双输入 kernel 阻塞；
- `register.py`：`AutogradCUDA + CUDA` 双键注册及调用计数。

默认 `register_a1()` 保持 `impl="native"`（前向 native redispatch，注册后
反向由自建 autograd 节点计算）；开发验收显式选择 `impl="flaggems"`。
当前 P800 实测候选未普遍快于 native，因此不把性能提升作为当前结论。

## 使用

```bash
# 三层验证；单卡隔离容器可覆盖逻辑设备号
TANH_TEST_DEVICE=cuda:0 python3 ops/tanh/example.py p800-kunlunxin-gems5

# 黄金
python3 ops/tanh/script/gen_golden.py
TANH_TEST_DEVICE=cuda:0 python3 ops/tanh/script/check_accuracy.py \
  --impl flaggems --profile p800-kunlunxin-gems5

# shape × dtype 前反向性能矩阵
TANH_TEST_DEVICE=cuda:0 python3 ops/tanh/script/bench_perf.py \
  --profile p800-kunlunxin-gems5 \
  --json-out ops/tanh/reports/perf_p800_20261223.json
```

详见 [REPORT.md](REPORT.md)、[PLATFORM.md](PLATFORM.md) 和
[reports/test-report.md](reports/test-report.md)。
