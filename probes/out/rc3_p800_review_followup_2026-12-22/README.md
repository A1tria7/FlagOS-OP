# FlagOS-OP issue #88 复审跟进材料（昆仑芯 P800 · p800-kunlunxin-gems5）

[管理方复审](https://github.com/FLAG-OP/FlagOS-OP/issues/88#issuecomment-7935560493)列出 5.0 可立即推进的四项。本目录是这四项的最小复现、修复前后的真机结果和 diff。**它们都不是交接包步骤，不改变 RC3 的正式验收结论**（RC3 的原始证据在 `rc3_platform_p800_kunlunxin_gems5_2026-12-19/`）。

| 项 | 目录 | 交付 |
|---|---|---|
| 1 公共验收脚本 | `item1-verify-script/` | 最小 diff、CPU 回归、真机核对；PR [#100](https://github.com/FLAG-OP/FlagOS-OP/pull/100) |
| 2 Linear 路由 | `item2-linear-routing/` | 同输入四入口对照、调用链、路由开关证据 |
| 3 SpMM 反向 | `item3-spmm-backward/` | 三分法求导、失败链定位、可验证替代路径及其验证 |
| 4 全量 enable | `item4-full-enable/` | 启用前后拷贝对比、归因、修复 diff、修复后验证 |

## 环境

与首轮相同：物理 XPU2 作逻辑 0 号卡（`CUDA_VISIBLE_DEVICES=2`）；未改动的 RC3 wheel，SHA256 `d03bd6560518d282230b8bde6a3a4cfeb849ae1cbe834781d5fc0b3fcb87de49`；厂商容器内的一次性 venv，安装与卸载只作用于该 venv。FlagGems `5.0.0`（容器 site-packages）、xmlir `1.0.0.1`（XMLIR--e557c4cf-dev+2026060515，XRE 5.13.0.0）、Triton `3.0.0`、torch `2.9.0+cu129`。执行日期 2026-12-22。

## 1. 公共验收脚本

- `verify_installed.diff`：对 RC3（`58a5d02`）`scripts/verify_installed.py` 的最小 diff，25 行增删。只在确认受影响的 P800 原生参考前向关闭 `scale_grad_by_freq`，覆盖 baseline 与 context 退出后的原生快照；CPU 参考反向与注入调用仍用 `True`。
- `unit-tests-patched.txt`：新增的 9 个 CPU 回归在补丁后的脚本上全部通过。`unit-tests-unpatched-verifier.txt`：同一套用例打在未修改的 RC3 脚本上 8 个失败。`unit-suite-comparison.txt`：整套 `tests/unit` 的失败集合与未修改时一致。
- `device-verify/`：`summary.json` 是汇总，`p800-kunlunxin-gems5.json` 是全量运行的报告，`worker-*.stdout` 是 embedding 单入口四种模式的原始结果，`console.log` 是控制台。

```bash
# 单测（RC3 源码副本 + 补丁，CPU）
python3 -m pytest tests/unit/test_verify_installed_embedding_reference.py -q
# 真机：一次性 venv 中安装 RC3 wheel，换入补丁后的脚本，再卸载
python3 item1_device_verify.py --qual <含补丁脚本的 qualification 目录> --orig-qual <原 qualification 目录> --out <输出目录>
```

真机结果（embedding 单入口，经脚本自带的 `--_worker` 入口）：

| 模式 | 结果 | 主消费者命中 | inference 命中 | 输出最大误差 | 梯度最大误差 | padding 行 | 重复索引行 | 退出后命中 |
|---|---|---|---|---|---|---|---|---|
| baseline | passed | 0 | — | 3.7e-9 | 0 | 0 | 1.0 | — |
| only | passed | 6 | 1 | 3.7e-9 | 0 | 0 | 1.0 | 7 |
| context | passed | 6 | 1 | 3.7e-9 | 0 | 0 | 1.0 | 7 |
| spawn | passed | 6 | 1 | 3.7e-9 | 0 | 0 | 1.0 | 7 |

参考是独立计算的 fp64 稠密值。频次缩放后索引 1（出现两次）的梯度是 1.0 而不是 2.0；padding 行 0 全零。context 退出后的两次原生快照没有增加命中。

全量运行（1 条基线 + 9 入口 × 4 模式）按首错、连带失败、未触达分类，合计 8/37：

| 模式 | 通过 | 首错 | 连带失败（已消费，同一 worker 失败） | 未触达 |
|---|---|---|---|---|
| only（每入口一个 worker） | 7 | linear（零命中）、spmm（反向，各自独立） | — | — |
| all（单 worker） | 0 | embedding | — | sdpa_math、linear、gelu、layer_norm、native_layer_norm、softmax、_softmax、spmm |
| context（单 worker） | 0 | linear（零命中） | embedding（7）、sdpa_math（7）、softmax（7）、_softmax（7） | gelu、layer_norm、native_layer_norm、spmm |
| spawn（单 worker） | 0 | 同 context | 同 context | 同 context |

softmax、_softmax 的命中来自 sdpa_math 消费者的内部调用。原版 `check_qualification.py` 复判：`validated=[]`、`errors=["Failed self-test"]`、缺其余五套环境。

## 2. Linear 路由

`item2_linear_routing.py <scenario>`，四个场景各一个进程，同一组 fp32 输入（2×8 · 4×8 + bias，另测 3 维无 bias 与梯度），RC3 wheel 装入一次性 venv。

**自然入口的身份与路由证据**：本栈 `torch.nn.functional.linear` 是 `torch_xmlir.nn.linear.linear`（`site-packages/torch_xmlir/nn/linear.py`），不是 `torch._C._nn.linear`。Python 层调用链固定为 `linear.py:150:linear → linear.py:102:_linear`。`_linear` 默认（`XMLIR_USE_HYDRA_LINEAR` 未设即为 1）调一次 `hydra_linear`；设置 `FORCE_NN_LINEAR` 时改走 `torch._C._nn.linear`，即 `aten::linear`。下表的 `hydra 调用` 是在 `hydra_linear` 上包一层计数得到的。

| 场景 | 入口 | 命中增量 / 次 | hydra 调用 | 输出最大误差 | 梯度 |
|---|---|---|---|---|---|
| 原生（未注入） | 四种入口 | 0 | F.linear、nn.Linear 各 1；其余 0 | 0（逐位相同） | 相同 |
| 注入，默认路由 | `F.linear`、`nn.Linear` | **0** | 1 | 0 | 正常 |
| 注入，默认路由 | `torch._C._nn.linear`、`aten.linear.default` | **+1** | 0 | 0 | **失败** |
| 注入，`FORCE_NN_LINEAR=1` | `F.linear`、`nn.Linear` | +1 | 0 | 0 | **失败** |
| 注入，`flag_gems.enable()` | `F.linear`、`nn.Linear` | 0 | 1 | 0 | `F.linear` 失败（FlagGems kernel） |

- **只有直调命中**。自然入口 `F.linear` / `nn.Linear` 在默认路由下不经过 `aten::linear`，命中增量为 0，这个结论保留。
- `FORCE_NN_LINEAR=1` 下的命中是**改路由后的命中，不是自然入口通过**。它是 torch_xmlir 自带的环境变量开关，无需改厂商代码；代价是 `F.linear` 不再走 hydrax 融合路径。是否采用由管理方判断候选清单。
- 直调支持范围：`torch.ops.aten.linear.default` 与 stock 绑定 `torch._C._nn.linear` 的前向命中，输出与原生逐位相同。
- **新观察**：注入后经 `aten::linear` 求梯度失败。候选的注册键是 `CUDA`（`registered_keys: ['CUDA']`，见 `scenarios/dispatch-evidence.json`），这使 `aten::linear` 不再先分解再进 autograd，而是激活了 stock 的 `linear_backward` 公式；该算子在本栈不可执行（`Could not run 'aten::linear_backward' … CPU backend`）。原生路径的梯度正常。候选对 linear 登记的范围是“推理前向”，验收消费者也在 `no_grad` 下调用，所以不影响验收；训练场景需要注意。

## 3. SpMM 反向

`item3_spmm_backward.py [--with-compat]`，RC3 wheel 装入一次性 venv，候选拟经 `flag_gems.use_gems(include=["spmm"])` 与 `torch.sparse.mm` 进入，即验收消费者的 CSR 小训练步（3×3 CSR、4 个非零、3×4 右矩阵）。参考是 fp64 CPU 稠密计算。

| 求导 | 修复前 | 替代路径安装后 |
|---|---|---|
| 纯栈 `autograd.grad(sum(sparse.values()**2), values)` | 失败 | 通过，误差 0 |
| 仅 RHS | 通过，dRHS 误差 3.5e-10 | 通过，3.5e-10 |
| 仅 values | **失败** | **通过，dvalues 误差 9.7e-11** |
| 两者同求导 | **失败** | **通过，dvalues 9.7e-11、dRHS 3.5e-10** |

前向 out 与 loss 对参考的误差是 3.3e-9 和 1.3e-10，前后一致。

**失败链定位**：`values` 叶子的梯度要经过 PyTorch 自带的 `SparseCompressedTensorBackward0`。它调用 `aten.sparse_mask`，XMLIR 的实现对 bool 张量做 `index_add_`，在 `aten_capture/eager_customized/index_add.cpp:214` 报 `[NOT IMPLEMENTED]`，厂商日志是 `scalar type of (ret, index) : (kbool, kint64) combined is unsupported`（`xdnn_pytorch_wrapper/index_add.cpp:44`）。候选自身的前向与反向语句直接调用全部正常；算子级的逐条追踪见首轮证据的 `diagnostics/spmm-backward/`。实际被分发的构造算子是 `aten::sparse_compressed_tensor.comp_plain_value_size`。

**可验证替代路径**：`p800_csr_constructor_autograd_compat.py`（约 60 行）替换该构造算子的 AutogradCUDA 核，反向在梯度带有相同稀疏模式时直接取 `grad.values()`，否则从稠密梯度里取模式位置，不经过 `sparse_mask`。经验收脚本自带的 `--_worker` 入口核对 spmm 单入口：

| 安装方式 | only | context | spawn |
|---|---|---|---|
| 未安装 | 失败（前向命中 1，反向报错） | — | — |
| 只装在父 worker 进程 | 通过，命中 6；对稠密参考 out 7.5e-9、loss 0、dvalues 2.3e-10、dRHS 4.7e-10 | 通过，命中 6，退出后不增长 | 失败（子进程没有安装） |
| 每个进程安装（`zz_csr_compat.py` 启动钩子） | 通过，命中 6 | 通过，命中 6 | 通过，命中 6 |

**边界**：这是对 stock 算子 autograd 核的进程级覆盖，只覆盖 CSR 与 CSC，块压缩布局抛 `NotImplementedError`；它是对厂商缺口的绕行，不是修复。要进入候选包必须像 wheel 的启动钩子那样在每个进程安装（spawn 模式证明了这一点），是否采用由管理方判断。厂商记录：本侧没有，已给出可交给厂商的最小复现。上游相近工作见 [flagos-ai/FlagGems #11330](https://github.com/flagos-ai/FlagGems/pull/11330)（XPU 上 `sparse_mask` 与稀疏构造的 autograd，进行中，针对 COO）。

## 4. 全量 enable

`item4_copy_matrix.py <副本目录|site> <native|enable> <op>`，每个“变体 × 操作”一个进程（`invalid device function` 会污染设备上下文）。输入与验收消费者的 embedding 权重同式（32×16 fp32），结果对 fp64 CPU 参考。

| 操作（启用 `flag_gems.enable()` 后） | 原生（未启用） | 安装版 5.0.0 | v0 打标副本 | v1 局部禁用 copy | v2 修复副本 |
|---|---|---|---|---|---|
| `w.t().contiguous()` | 通过 | **失败** | 失败，命中回退 1 次 | 通过 | 通过 |
| `y.copy_(w)`，连续源 | 通过 | 通过 | 通过（回退 1 次也成功） | 通过 | 通过 |
| `y.copy_(w.t())`，非连续源 | 通过 | **失败** | 失败，命中回退 1 次 | 通过 | 通过 |
| `w[::2].contiguous()` | 通过 | **失败** | 失败，命中回退 1 次 | 通过 | 通过 |
| `expand(...).contiguous()` | 通过 | **失败** | 失败，命中回退 1 次 | 通过 | 通过 |

通过项对参考的最大误差均为 3.7e-9。

- **定位**：v0 在 `_kunlunxin/ops/copy.py` 的回退分支（`redispatch(CompositeExplicitAutograd)`）打了标记，四个失败操作各命中一次，形状与步长和操作一一对应（`matrix/*.log` 里的 `FLAGGEMS_COPY_FALLBACK`）。回退绕开了 XMLIR 注册在 CUDA 键上的原生 `copy_`，落入 stock ATen 的 CUDA 代码；连续源的回退可以成功，非连续源需要 TensorIterator 的设备 kernel，在 XPU 上报 `CUDA error: invalid device function`。
- **归因**：v1 把 `copy`、`copy_` 加进后端的 `CUSTOMIZED_UNUSED_OPS`，FlagGems 不再替换它们，四个操作全部恢复。
- **修复 diff**：`diffs/flaggems-5.0.0-kunlunxin-copy-fix.diff`，两行——`_can_use_triton` 不再因源非连续而回退，交给 Triton 拷贝 kernel。四种形态结果正确。上游 master 的这份文件已经改写，diff 只对应安装的 5.0.0。
- **修复后验证**（v2 副本经临时 `.pth` 成为默认导入的 FlagGems，父子进程一致）：
  - 全量运行：all 模式的 embedding **前向命中 1 次**，随后反向失败于 FlagGems 的 Triton `nonzero_kernel`（候选 `embedding_backward → index.py:317 index → nonzero.py:92`），XPU runtime 报 `error code= 719, unspecified launch failure`；其余 8 个入口仍未触达。only、context、spawn 三种模式不变。
  - 上游探针：失败数从 3 降到 2，`aten._scaled_dot_product_flash_attention` 的 FlagGems 模式转为通过；`aten._flash_attention_forward` 的 native（XMLIR 未注册设备实现）与 FlagGems 模式（`flash_api.py:803` 的 `TypeError`）不变。
- 结论：全量启用在 P800 上至少有两个相互独立的阻塞点，`copy_` 回退只是第一个；`nonzero_kernel` 的启动失败需要 FlagGems 或 XMLIR 侧跟进。上游相关：[flagos-ai/FlagGems #10754](https://github.com/flagos-ai/FlagGems/issues/10754)（昆仑芯 `copy_`，跨设备场景）、[#7607](https://github.com/flagos-ai/FlagGems/issues/7607)（`copy_` 回落分支分析）。本次没有向上游提 issue。

## 环境与 4.2

- XPU2 在本轮前后各通过一次最小样例。`nonzero_kernel` 的失败是真实的设备 kernel 异常，在 XPU2 上留下 3 次看门狗事件（12:35–12:37），之后样例仍通过；没有重复触发。
- XPU1 当天仍有其他进程持续报 kernel 异常，继续交节点管理员排查，本轮未使用。
- 4.2 环境仍无容器（本节点只有 5.0 的 conda 环境，容器内无 docker CLI），保持阻塞。

## 脱敏

机器绝对路径已替换为占位符：`<workdir>`（执行人的工作目录，含一次性 venv 与各项副本）、`<kit>`（交接包解压目录）、`<conda-env>`（厂商容器基础环境）、`<tmpdir>`（临时文件）、`<xmlir-build>`（XMLIR 错误信息自带的厂商构建路径前缀）。脚本中的字面路径同样被替换，`zz_csr_compat.py` 等是当次运行的记录副本，重跑前需按本机路径调整。仓库自身文本里的路径与脚本 shebang 不是测试机路径，原样保留。已扫描：没有 IP 地址、令牌或口令、内部主机名、邮箱。
