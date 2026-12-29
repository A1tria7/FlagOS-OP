# 平台绑定清单（Platform Binding）— copy_

> 当前交付包含三个平台：**cambricon**（MLU590）、**p800-kunlunxin**（昆仑芯 P800 / XMLIR）与 **ascend910**（华为昇腾 Ascend 910C / `Ascend 910_9382`）。
> 本文件记录不可凭直觉搬运的绑定结论；跨平台移植时逐项重验。

## 1. 可直接复用（平台无关）

| 内容 | 位置 |
|---|---|
| 语义参考 | `reference.py` |
| 黄金规格与数据 | `goldendata/`（CPU 生成，天然跨平台） |
| 三层测试与性能脚本 | `test/`、`script/` |
| A1 注册选择器 | `register.py`（`_BACKENDS` + `_DEVICE_PROBE`） |

## 2. cambricon（MLU590）绑定

| 项 | 结论 |
|---|---|
| A1 拦截 key | `AutogradPrivateUse1`（兼容 `PrivateUse1`） |
| 设备探测 | `import torch_mlu` + `torch.mlu.is_available()` |
| 实现路径 | A1 · Triton |
| 黄金 | 78/78，0 fail |
| 性能基线 | `perf/baselines/cambricon.json` |

## 3. p800-kunlunxin 绑定

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | Triton |
| 黄金 | 78/78，0 fail |
| 性能基线 | `perf/baselines/p800-kunlunxin.json` |

**P800 绑定结论**：dst=bf16 且 src 非 bf16 时先用原生 type_as 转换；P800 原生 copy_ 广播路径实测错值，reference 已物化广播源后判卷。

## 4. ascend910（Ascend 910C / Ascend 910_9382）绑定

| 项 | 结论 |
|---|---|
| 设备呈现 | `torch_npu`（CANN 9.0.0）；`device.type == "npu"` |
| A1 拦截 key | 入口接收 `AutogradPrivateUse1`（兼容 `PrivateUse1`），底层绑定 `PrivateUse1` |
| 设备探测 | `import torch_npu` + `torch.npu.is_available()`；与 `cambricon` 同享 `PrivateUse1` 家族时按活跃栈自动路由 |
| 实现路径 | A1 · Triton（[kernel/ascend910.py](kernel/ascend910.py)，FlagAKA 多分支生成与真机审计晋升） |
| 黄金 | 78/78，0 fail（`max_abs_err = 0.00e+00`）+ 9×9 全 dtype 矩阵 162/162 通过 |
| 性能基线 | [perf/baselines/ascend910.json](../../perf/baselines/ascend910.json)（8192² fp32 `0.491 ms` / `1093.72 GB/s`） |

**Ascend 910C 绑定结论**：
1. **分发键绑定**：`torch_npu` 未在 `AutogradPrivateUse1` 覆写 `aten::copy_`，PyTorch `VariableType::copy_` 在 `Autograd` 层维护 `CopyBackwards`、叶子张量保护与 `_version` 自增后下发 `PrivateUse1`；因此 `register_a1` 绑定 `PrivateUse1` 即可同时拦截 `eager` / `no_grad` / `inference_mode` / `autograd` 四种模式。
2. **跨设备防递归**：`torch_npu` 未注册 `aten::_copy_from`，不能使用 `CompositeExplicitAutograd` redispatch 处理 `cpu <-> npu` 拷贝，且内部调用 `.to()` / `.cpu()` 会递归重入 `copy_`。本实现使用 CANN PyACL `acl.rt.memcpy_async` + `acl.rt.synchronize_stream` 完成 `H2D` / `D2H` 直传，零 ATen 重入。
3. **编译器与片上 UB 约束**：
   - FlagTree 3.5.1 中 kernel 内动态 `for ... in range(...)` 会触发 `triton.experimental.tle` 的 `No module named 'shmem'` 编译错误，故全部采用 1D/2D 网格分解 + `tl.static_range` 编译期展开 + Host 侧按 `coreDim <= 65535` 分块启动；
   - Ascend 910C 单 AIV Vector Core UB 上限 `192 KB`（`1,572,864 bits`）：连续快速路径固定 `BLOCK=4096`（小 shape `UNROLL=1`、大 shape `UNROLL=2`）；2D 转置核仅在单位步长转置平面启用（`<=2B` 用 `64×64`、`>=4B` 用 `32×64`）；广播/类型转换核用 Scalar Unit 计算行基址 + 尾轴 1D MTE 连续突发读写（UB 仅 `4~8 KB`）；
   - DaVinci V220 `hivm.hir.vcast` 不支持 `int*/bool <-> bf16` 直接转换，经 NPU 侧 `fp32` 临时缓冲两阶段 Triton kernel 桥接；
   - 严禁对接收临时视图（`.view(torch.int8)`）的 kernel 使用 `@libentry()`（Python 回收临时视图复用 `id()` 会导致 `@libentry` 命中过期 `data_ptr` 缓存），并在启动前调用 `torch_npu._C._npu_getCurrentRawStream` 排空 Host `OpCommand` 队列，防止 `_npu_getCurrentRawStreamNoWait` 造成入流乱序。

## 5. 新平台接入

按 `MERGE.md` 七步走；`register.py` 的 `_BACKENDS` 加一行，补该平台的
`_DEVICE_PROBE` 与 kernel/实现选择即可。
