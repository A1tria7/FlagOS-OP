# contiguous

`aten::contiguous` 的多平台（Cambricon MLU590 · 昆仑芯 P800 · 华为昇腾 Ascend 910C）实现，路线 **A1**，开发级别 **Triton 级**。

## 定位

| 项 | 值 |
|---|---|
| 宿主 | 标准 aten 算子（`torch.Tensor.contiguous`） |
| 路线 | A1：`register_a1(dispatch_key="AutogradPrivateUse1", counter=None, platform=None)`；兼容 `PrivateUse1` / `AutogradCUDA` / `CUDA` |
| 设备 | `cambricon`（MLU590-M9）· `p800-kunlunxin`（P800 / XMLIR）· `ascend910`（Ascend 910C / `Ascend 910_9382`） |
| 语义 | 已连续返回 self（别名）；否则新连续张量；覆盖 `contiguous_format` |

## 运行方式

```bash
cd ops/contiguous
# Cambricon MLU
python3 example.py cambricon
python3 script/check_accuracy.py --impl triton --device mlu
python3 script/bench_perf.py --device mlu --impl triton

# Ascend 910C (ascend910)
python3 example.py ascend910
python3 test/kernel_level.py ascend910
python3 test/op_level.py ascend910
python3 test/framework_level.py ascend910
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device npu:0
python3 script/bench_perf.py --device npu:0 --impl triton
```

## 关键点 / 坑

1. **#11**: Triton 启动包 `torch_device_fn.device`。
2. 转置型 2D 必须走分块 swiz / `tl.trans` 片上转置（MLU `_contig_2d_swiz`、Ascend 910C `flag_aka_contig_batched_2d_transpose_kernel`），否则逐元素 gather 慢 35x~80x（见 [reports/performance.md](reports/performance.md)）。
3. `channels_last` 等 `memory_format` 在 MLU/P800 走原生回退，在 `torch_npu` 按原生契约抛出 `RuntimeError("NPU contiguous operator only supported contiguous memory format.")`。
4. 参考实现用原生 `.contiguous`：op 层需在注册前取原生参考；Ascend 910C 上 `torch_npu` 在 `AutogradPrivateUse1` 层不向 `PrivateUse1` redispatch，故 `register_a1` 双键绑定 `AutogradPrivateUse1 + PrivateUse1` 并附 `_ContiguousAutogradFn` 反向节点以同时覆盖 `eager` / `autograd` / `inference_mode`。

## 注册契约（2026-10-12）

`register_a1` 统一支持 `counter` 与显式 `platform`：

```python
register_a1(
    dispatch_key="AutogradPrivateUse1",
    counter={"n": 0},
    platform="cambricon",
)
```

- canonical key：`AutogradPrivateUse1`
- 兼容旧 profile / 脚本态 key：`PrivateUse1`
- 实现导入：包态优先，单算子脚本态 fallback
- 包入口：`from ops.contiguous import register_a1`

详见 [REPORT.md](REPORT.md)。
