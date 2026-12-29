# 诊断材料说明

本目录与上层的两个 `retest-*` 目录是执行人为定位失败另跑的材料，**不属于交接包步骤**，不改变任何一次正式运行的结论。每项只改一个因素，原始失败保留在正式目录中。每个 `.txt` 都可由同目录的脚本重新生成（`regen_diagnostics.sh`）。

所有诊断都在同一张卡上执行：`CUDA_VISIBLE_DEVICES=2`，逻辑 `cuda:0` = 物理 XPU2。除 `retest-installed-patched-verifier/` 安装过未改动的 RC3 wheel 外，其余脚本不经过 wheel；标明“候选源码”的脚本从固定提交 `58a5d02` 解压出的源码目录加载 kernel 文件（与 wheel 内打包的是同一批文件）。

## 设备与映射

| 文件 | 内容 |
|---|---|
| `xpu1-hang/sample.py`、`sample_xpu1_console.txt` | 4 步最小样例（导入自报 → 显存分配 → kernel 启动 + 同步 → 数值校验）在**物理 XPU1** 上的原始输出：STEP1、STEP2 正常，卡在 STEP3，8 分 22 秒后由执行人清理 |
| `xpu1-hang/xpu1_hang_proc.txt` | 卡死时的进程状态：主线程 `R` 态忙等，`timeout 300` 发出的 SIGTERM 无效 |
| `xpu1-hang/xpu-smi_during_xpu1_hang.log` | 卡死时的 xpu-smi：XPU1 利用率 100%、166 MiB |
| `xpu1-hang/dmesg_xpu1_events.txt` | 内核日志中物理 XPU1（PCI `0000:16:00.0`）的看门狗事件：12-17 至 12-19 共 10 次 `KL_XID_KERNEL_EXCEPTION`，含本次样例的 `constant<float>` kernel（12-19 22:58:18）以及 12-19 17:28 的 64 字节 H2D 拷贝超时 |
| `xpu1-hang/sample_xpu2.log` | 同一样例在物理 XPU2 上 9 秒 STEP4 PASS |
| `card-mapping/card_mapping.py`、`.txt` | 在逻辑 `cuda:0` 上只分配 1 GiB 显存（不启动 kernel），用 xpu-smi 的显存增量确认逻辑 `cuda:0` 由物理 XPU2 服务 |
| `card-mapping/xpu_smi_during_source.log` | 正式 `source` 运行期间的 xpu-smi 采样：只有 XPU2 有显存占用 |

结论：会话默认映射 `CUDA_VISIBLE_DEVICES=1,2` 下逻辑 `cuda:0` = 物理 XPU1，该卡当前 kernel 执行楔死，按工单“卡死即停止重复压测”未再使用；同一授权集合内的物理 XPU2 正常，本轮以 `CUDA_VISIBLE_DEVICES=2` 将其映射为逻辑 `cuda:0`。**XPU1 需要节点管理员复位或排查。**

## 源码回归的 3 条失败

| 文件 | 对应失败 | 结论 |
|---|---|---|
| `layernorm-negative/` | `layer_norm`、`native_layer_norm` 的 kernel 用例 | 用例 1c 负例期望 `RuntimeError`。本栈 XMLIR 定制的原生算子对非法 `normalized_shape` 抛 `ValueError: [INVALID PARAMETER]`；对与 `normalized_shape` 不一致的 weight **不报错、静默接受**。CPU 上两者都是 `RuntimeError`。候选实现是纯 redispatch，原样继承这两种行为 |
| `spmm-backward/`（两份脚本） | 无（源码回归的 spmm 三层均通过）；对应安装检查 only 模式的 spmm 失败 | 候选自身的前向、反向语句直接调用全部正常。失败只出现在 autograd 引擎把 CSR 梯度回传给 `torch.sparse_csr_tensor(...)` 的 `values` 叶子时：PyTorch 自带的 `SparseCompressedTensorBackward0` 公式调用 `aten.sparse_mask`，其 XMLIR 实现内部对 **bool** 张量做 `index_add_`，报 `[NOT IMPLEMENTED]`。只对稠密矩阵求导正常 |
| `../retest-source-spmm-device/` | `spmm` 的 framework 用例 | 只改一个因素：导出 `SPMM_TEST_DEVICE=cuda:0` 重跑 `run.py source`。spmm framework 通过（out_diff 0、propagation_diff 0、基线零命中、注入 10 次），结果变为 25 passed、2 failed。原因：`ops/spmm/_profile.py` 对 `p800-kunlunxin` 硬编码默认 `cuda:1`，子进程只按名字重解析设备，交接包的 `--device 0` 与单卡可见设置都传不进去 |

## 安装检查的失败

| 文件 | 对应失败 | 结论 |
|---|---|---|
| `embedding-native/` | 正式运行：未注入基线第一条 | 不经过 wheel，直接调原生 `F.embedding(..., padding_idx=0, scale_grad_by_freq=True)`：**任何梯度模式下前向都抛** `RuntimeError: Check scale_grad_by_freq == false failed ... unimplemented`；`scale_grad_by_freq=False` 时前向、反向正常；CPU 两者皆可。基线消费者正是这样调用 |
| `../retest-installed-patched-verifier/` | 正向 37 条的真实状态 | 只改一个因素：`verify_installed.py` 中 dense/原生参考消费者的 embedding 前向改为 `scale_grad_by_freq=not dense_reference`（该标志不影响前向取值；补丁为 `verify_installed.diag.patch`，原文件为 `verify_installed.orig.py`）。基线通过后：only 7/9；linear 四种模式零命中；spmm 前向命中后反向失败（即上面的 `spmm-backward/`）；all 在第一个入口 embedding 处中止；context、spawn 在 linear 零命中处中止。原版 `check_qualification.py` 复判：`validated=[]`、`errors=["Failed self-test"]` |

| `../retest-installed-patched-verifier/diag_installed_retest.sh` | 同上 | 当次复测的驱动脚本记录：路径已脱敏为占位符，按本机路径调整后才能重跑 || `pure-stack/` | all 模式中止；上游探针 2 条失败 | `flag_gems.enable()` 后 FlagGems 5.0.0 的 `copy_` 对非连续源回退到 stock 组合实现，在本栈报 `CUDA error: invalid device function`：`w.t().contiguous()`、`empty.copy_(w.t())`、`index_select` 均复现；未启用 FlagGems 时同样的调用正常。`CUDA_LAUNCH_BLOCKING=1` 下定位。`dense.sparse_mask(csr)` 与 `autograd.grad(sum(sparse.values()**2), values)` 的纯栈复现也在其中 |
| `pure-stack/native_copy_and_index_add_probes.txt` | 排除项 | 未启用 FlagGems 时，置换布局拷贝、`index_select`、大小两种 `index_add_` 全部正常 |

linear 零命中是已登记的平台事实（候选 `ops/linear/kernel/p800_kunlunxin.py` 文件头）：本栈 `torch.nn.functional.linear` 被 torch_xmlir 替换为 `torch_xmlir.nn.linear.linear`（hydrax 融合路径），`aten::linear` 只有直调 `torch.ops.aten.linear` 才命中；验收消费者用的正是 `F.linear`。

## 4.2 环境

`p800-kunlunxin_lock_vs_gems5_container.txt`：在本容器里跑 `check_env.py --device p800-kunlunxin`，6 项不符，说明本容器不能充当 4.2 环境。

## 重新生成

```bash
# <archive>/diagnostics 为本目录；<src> 为固定提交 58a5d02 解压出的源码根目录；PY 为带厂商栈的解释器
PY=/path/to/python regen_diagnostics.sh <archive>/diagnostics <src>
```

每个探针一个进程。`xpu1-hang/`、`card-mapping/` 与两个 `retest-*` 目录是当时的原始记录，不由该脚本重建。
