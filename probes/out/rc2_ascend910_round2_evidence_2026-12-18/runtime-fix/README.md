# 运行时修复：昇腾全量启用下为非原地 `aten::square` 补回输入梯度（2026-12-22）

对应 #86 第二轮复审的“请先推进框架修复”和验收目标。FlagGems 侧由上游另行跟进（FlagGems#12606）。候选包要在昇腾上通过验收，需要自己处理这一处，所以修复落在本仓的 wheel 运行时：PR #102，基线 `release/0.17.0rc3`。

本目录是带该修复的诊断 wheel 在官方 RC3 交接包上的安装检查证据。诊断 wheel 不是发布渠道，也不代表 RC3 已在昇腾验收。

## 结论

带修复的诊断 wheel 通过了官方 RC3 交接包 `installed_checks.py` 的完整流程：verify **49 / 49**，单环境复判 `validated = ["ascend910"]`，错哈希负例实际报 `Wrong wheel SHA256`，`cleanup = restored`。官方 RC3 wheel 在同一份交接包上是 48 / 49，剩的一条是 `spmm` 的 all 模式。原包记录见 [RC3 目录](../../rc3_ascend910_platform_2026-12-22/README.md)。

## 修复做了什么

FlagGems 只把非原地 `aten::square` 登记到设备键，取代了 ATen 为它声明的 CompositeImplicitAutograd 分解。全量启用后 `AutogradPrivateUse1` 落到 torch_npu 的后端回退，`x.square()` 的 `grad_fn` 变成 `CppFunction`，输入梯度丢失。机理与七组对照见 [`../square-fix/README.md`](../square-fix/README.md)。

运行时在 FlagGems 注册 `square` 时把它换成可求导的实现：前向仍是 FlagGems 的 kernel，反向是 `2x`，同时登记设备键和本后端的 Autograd 键。

- 只对 `ascend910` 开启。它不是清单里的算子，不计入安装组合，`status()["operators"]` 里没有它。
- 只在 FlagGems 确实要注册 `square` 时生效。only、context、spawn 三种模式不注册 `square`，行为不变。
- `square_` 与 `square.out` 保持 FlagGems 原样，二者与 ATen 的偏差单列在 `../square-fix/README.md` 第 2 节。

## 构建

| 对象 | SHA256 |
|---|---|
| 官方 RC3 wheel | `d03bd6560518d282230b8bde6a3a4cfeb849ae1cbe834781d5fc0b3fcb87de49` |
| 干净 `release/0.17.0rc3` 在本机重建的 wheel | 同上，与官方逐字节一致 |
| 诊断 wheel | `a2b580db8ecc5775af7ba1b5db35fc31dc13bdf06dfd20cd642d669893428331` |
| 诊断 qualification 包 | `83716a7d5c0dd0cca93120bb5a234407ab59a15ae7e229f224434c70975602ac` |
| 诊断 wheel 里的 `flagos_op/runtime.py` | `2e6918adf5954d0786a34841fc93cc558919be33e496015f9e9b0feb9cc4a8e8` |

诊断 wheel 与官方 wheel 的 66 个成员里只有三处内容不同：`flagos_op/runtime.py`，以及由它派生的 `flagos_op-0.17.0rc3.dist-info/RECORD` 和 `flagos_op/manifest.json`。明细在 `build-info.json`。

**诊断交接包副本。** RC3 的 `installed_checks.py` 从脚本同目录的 `release-metadata.json` 读取 wheel 的预期哈希。我复制了一份官方交接包，只把元数据里 wheel 和 qualification 包的两个哈希换成诊断值。`installed_checks.py` 与官方逐字节相同。差异见 `build-info.json` 与 `diag-kit-release-metadata.json`。

## 安装检查

设备 `Ascend910_9382` 逻辑 0 号卡，torch `2.10.0+cpu`、torch_npu `2.10.0`、FlagGems `5.3.5`，可丢弃 venv。

```bash
python -I <kit>/installed_checks.py --profile ascend910 --qual <qual> --out <results> --disposable
```

| 步骤 | 退出码 | 结果 | 日志 |
|---|---|---|---|
| clean-environment、preflight、pip-check、install、attached | 0 | 62 个安装文件哈希核对，无不符 | `installed/installed-checks/` 同名文件 |
| verify | 0 | **49 / 49 通过** | `verify.json`、`ascend910.json` |
| qualification | 1 | 单环境复判：`validated = ["ascend910"]`，`errors = []`，`missing` 为 cambricon、mlu590、p800-kunlunxin、p800-kunlunxin-gems5、thead-ppu-c2 | `qualification.json` |
| reject-bad-hash | 1 | **`Wrong wheel SHA256`** | `reject-bad-hash.json` |
| reject-wrong-profile | 1 | `Detected stack does not match requested candidate profile` | `reject-wrong-profile.json`、`ascend910.wrong-profile.json` |
| disabled | 0 | `FLAGOS_OP_DISABLE=1` 下集成脱离 | `disabled.json` |
| gelu-tanh | 0 | `tanh_hits = 1`，`output_match = true` | `gelu-tanh.json` |
| uninstall、restore | 0 | `restored: true` | `uninstall.json`、`restore.json` |

错哈希负例用的是通过自检的 `ascend910.json` 的副本，只把 `wheel_sha256` 换成全零。那份副本没有归档。

正向 49 条，括号内为主消费者命中。基线 1 条通过，命中 0。每种模式的输出都一致。

| 算子 | only | all | context | spawn |
|---|---|---|---|---|
| embedding | passed（6） | passed（6） | passed（6） | passed（6） |
| sdpa | passed（6） | passed（6） | passed（6） | passed（6） |
| sdpa_math | passed（6） | passed（6） | passed（6） | passed（6） |
| efficient_attention | passed（6） | passed（6） | passed（6） | passed（6） |
| linear | passed（6） | passed（6） | passed（6） | passed（6） |
| layer_norm | passed（6） | passed（6） | passed（6） | passed（6） |
| native_layer_norm | passed（6） | passed（6） | passed（6） | passed（6） |
| gelu | passed（6） | passed（6） | passed（6） | passed（6） |
| matmul | passed（6） | passed（6） | passed（6） | passed（6） |
| softmax | passed（6） | passed（6） | passed（6） | passed（6） |
| _softmax | passed（6） | passed（6） | passed（6） | passed（6） |
| spmm | passed（6） | passed（6） | passed（6） | passed（6） |

- paired 入口的推理命中都是 1。embedding、gelu、spmm 只登记 Autograd 键，推理模式保留原生路径，没有推理命中，与清单一致。
- `autograd_companions.square` 只出现在 all 模式的诊断里，登记键为 `AutogradPrivateUse1` 与 `PrivateUse1`。

修复直接涉及的两个消费者，all 模式。修复前的数字取自官方 RC3 wheel 在同一份交接包上的运行：

| 消费者 | 官方 RC3 wheel | 诊断 wheel |
|---|---|---|
| spmm，dvalues 非零数 | 0 / 4，全零 | 4 / 4，`[0.001434592, -0.001240912, 0.00157145, 0.001173775]` |
| spmm，dRHS 非零数 | 0 / 12，全零 | 12 / 12，第 0 行 `[0.000134313, 0.000723565, 0.001214886, 0.001541778]` |
| sdpa_math，三路梯度与 only 模式的最大差 | dq 2.5e-4，dk 2.5e-4，dv 0 | dq 3.7e-9，dk 1.0e-9，dv 0 |

sdpa_math 在官方 wheel 上的差来自损失里的 `prob.square().sum()`：全量启用下这一项的梯度丢失。差异落在交接包的容差内，所以官方 wheel 的这条用例是通过的。

spmm 在 all 模式下的两路梯度与 only 模式一致到 1e-9。sdpa_math 消费者的损失里有 `prob.square().sum()`，这一项的梯度也接回来了。

### 逐模式核对

交接包里带梯度输出的消费者有三个：embedding（权重梯度）、sdpa_math（dq、dk、dv）、spmm（dvalues、dRHS）。其余九个只有前向输出。12 个算子的输入哈希在四种模式间一致。下表是每种模式的全部输出项对 only 模式的最大绝对差。only 模式下只有目标算子被替换，其余走原生路径，可以当作参照。

| 算子 | 输出项数 | all | context | spawn | all 模式下的梯度项 |
|---|---|---|---|---|---|
| embedding | 2 | 0 | 0 | 0 | dweight 0 |
| sdpa | 1 | 0 | 0 | 0 | 只有前向 |
| sdpa_math | 5 | 3.7e-9 | 0 | 0 | dq 3.7e-9，dk 1.0e-9，dv 0 |
| efficient_attention | 6 | 0 | 0 | 0 | 只有前向 |
| linear | 1 | 3.7e-9 | 0 | 0 | 只有前向 |
| layer_norm | 1 | 0 | 0 | 0 | 只有前向 |
| native_layer_norm | 3 | 0 | 0 | 0 | 只有前向 |
| gelu | 1 | 0 | 0 | 0 | 只有前向 |
| matmul | 1 | 0 | 0 | 0 | 只有前向 |
| softmax | 1 | 0 | 0 | 0 | 只有前向 |
| _softmax | 1 | 0 | 0 | 0 | 只有前向 |
| spmm | 4 | 4.7e-10 | 0 | 0 | dvalues 2.3e-10，dRHS 4.7e-10 |

context 与 spawn 的每一项输出都与 only 相同。all 模式的差来自 FlagGems 全量启用下的其他 kernel，最大 3.7e-9。spmm 在 all 模式下的 dvalues 与 CPU float64 参考逐项相差不超过 1.0e-10。

## 环境与设备映射

| 项 | 值 |
|---|---|
| 设备 | `Ascend910_9382`，16 个芯片可见 |
| 设备映射 | `ASCEND_RT_VISIBLE_DEVICES` 未设置。`npu-smi info -m` 显示 NPU 0 的 0 号芯片逻辑 ID 为 0、物理 ID 为 0。进程内的 `npu:0` 就是它 |
| 驱动 | npu-smi 26.1.1 |
| CANN | 9.0.0 |
| Python | 3.11.15 |
| torch、torch_npu | `2.10.0+cpu`、`2.10.0` |
| FlagGems | 5.3.5 |
| Triton | 3.5.1 |
| 解释器 | 可丢弃 venv，带系统 site-packages，没有预装 `flagos_op` |

## 范围与限制

- 伴生只在昇腾 910C、FlagGems 5.3.5 上验证过。其他栈上 FlagGems 的登记方式相同，但没有验证，所以没有开启。
- 昇腾短序列反向 dQ NaN 是另一个问题，在 #86 单列跟踪，与本次修复无关。安装检查的消费者不做注意力的反向，所以这里不受它影响。
- 这是诊断结果。包含修复的正式候选由管理方指定后，再按 #86 复验；原包、诊断和正式复验分开归档。

## 文件

- `README.md`：本页。
- `build-info.json`：官方与诊断的哈希、wheel 成员差异、诊断交接包副本与官方的差异。
- `diag-kit-release-metadata.json`：诊断交接包副本的元数据。
- `installed/installed-summary.json`：交接包入口的摘要。
- `installed/installed-checks/`：逐步日志，`ascend910.json` 是 49 / 49 的安装报告。
