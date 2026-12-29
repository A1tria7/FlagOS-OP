# RC3 在昇腾 910C 上的结果与运行时修复的诊断复验（2026-12-22）

关联 issue #86。三部分：

1. **RC3 官方交接包与官方 wheel，未做任何改动**：manage、develop、两套源码回归、上游探针，以及官方 wheel 的安装检查。
2. **带运行时修复的诊断 wheel**：用同一份官方交接包的安装检查复验，证据在 [第二轮材料的 runtime-fix/](../rc2_ascend910_round2_evidence_2026-12-18/runtime-fix/README.md)。
3. 两者的对照在“安装检查”一节。

官方交接包按 [v0.17.0rc3 预发布页](https://github.com/FLAG-OP/FlagOS-OP/releases/tag/v0.17.0rc3)的 SHA256 核验。诊断 wheel 不是发布渠道。两者都不代表 RC3 已在昇腾验收。

## 结论

| 步骤 | RC3 官方交接包 | 上一候选 RC2（#90） |
|---|---|---|
| manage | 通过，13 条命令全部退出 0 | 通过 |
| develop | 通过，15 条命令退出码符合预期，模板单测 44 passed | 通过 |
| source `ascend910` | **15 / 15 passed** | 14 passed、1 insufficient_evidence |
| source `ascend910-c2-vllm` | **27 / 27 passed** | 25 passed、1 insufficient_evidence、1 failed |
| upstream | 10 条探针 5 条失败 | 10 条探针 5 条失败 |
| installed，官方 wheel | **48 / 49**，`spmm` 的 all 模式 | 12 / 49 |
| installed，诊断 wheel | **49 / 49**（RC3 加 PR #102） | 48 / 49（RC2 加 #91） |

RC2 时的三条源码问题在 RC3 里都通过了：embedding kernel 的两条由 #92 补的 `max_err` 字段解决，gelu kernel 的一条由 #93 的固定输入解决。

安装检查从 12 / 49 到 48 / 49，来自 #91 的小 head_dim 修复。剩下的一条与候选版本无关，出在 FlagGems 的 `square` 上，见下一节。

## manage

设备 `Ascend910_9382`，逻辑 0 号卡。独立 venv 里只新增 build、hatchling、PyYAML，没有替换厂商栈的任何组件。

- 哈希与预发布页一致：源码 `7d0d128a08418d59…`、wheel `d03bd6560518d282…`、qualification `cdbdf9e39b00bd93…`。
- 本机重建的 wheel 与 qualification.zip 的 SHA256 和官方完全相同。
- 来源映射：20 算子、6 环境、53 组合；74 条唯一来源记录中 64 条已映射、10 条附原因排除。
- 源码计划 ascend 族 15 + 27 条。

## develop

与 RC2 一致：`embedding` 普通检查与严格检查通过；草稿创建成功，严格检查退出 1（预期）；重复创建退出 2，目录前后一致；扩展不改动原有文件；索引稳定，草稿不进交付表；模板单测 44 passed。

## 源码三层回归

`ascend910`：

| 算子 | kernel | op | framework |
|---|---|---|---|
| efficient_attention | passed（max_rel_err 2.2e-3） | passed | passed |
| sdpa | passed（max_err 3.9e-3） | passed | passed |
| sdpa_math | passed（max_err 7.8e-3） | passed | passed |
| embedding | passed（max_err 0.0） | passed | passed |
| spmm | passed（max_err 6.2e-4） | passed | passed |

`ascend910-c2-vllm`：

| 算子 | kernel | op | framework |
|---|---|---|---|
| sdpa_math | passed（max_err 7.8e-3） | passed | passed |
| embedding | passed（max_err 0.0） | passed | passed |
| linear | passed（max_rel_err 7.5e-3） | passed | passed |
| layer_norm | passed（max_err 0.0） | passed | passed |
| native_layer_norm | passed（max_err 0.0） | passed | passed |
| matmul | passed（max_rel_err 7.7e-3） | passed | passed |
| softmax | passed（max_err 3.8e-6） | passed | passed |
| _softmax | passed（max_err 0.0） | passed | passed |
| gelu | passed（max_err 9.8e-4） | passed | passed |

两套报告都是 `errors=[]`，选中用例全部实际执行。

**efficient_attention 的反向对拍这次通过，但问题没有解决。** 它的 kernel 用例在 S = 32、framework 用例在 S = 48 做反向，正是短序列 dQ NaN 会出现的长度。本次各跑了 1 次都通过；按次数报告是 1 / 1 和 1 / 1。此前的失败记录和两轮跟踪见[第二轮材料第 5 节](../rc2_ascend910_round2_evidence_2026-12-18/README.md)，触发条件仍未确定。

## 上游探针

与 RC2 相同，10 条里 5 条失败：

| 入口 | native | FlagGems |
|---|---|---|
| `aten.t` | passed | passed |
| `aten.split` | passed | passed |
| `aten._scaled_dot_product_efficient_attention` | failed | passed |
| `aten._flash_attention_forward` | failed | failed |
| `aten._scaled_dot_product_flash_attention` | failed | failed |

原生模式的三条失败是 torch_npu 把算子回退到 CPU 后抛 `NotImplementedError`；FlagGems 模式的两条失败是 `flash_api.py` 调 `get_device_properties` 时抛 `Expected a npu device, but got: cuda`。上游探针失败只作记录。

## `check-env`

与 RC2 相同：三个带该步骤的运行都退出 1，唯一不符项是 `triton 3.5.1 → (未安装)`，是探测顺序造成的误报，实际版本 3.5.1。见[第二轮材料第 3 节](../rc2_ascend910_round2_evidence_2026-12-18/README.md)。

## 安装检查：官方 wheel 与诊断 wheel

两次都只用官方 RC3 交接包的 `installed_checks.py`，脚本逐字节相同，可丢弃 venv，设备 `Ascend910_9382` 逻辑 0 号卡。唯一区别是 wheel：官方是 `d03bd656…`，诊断是 `a2b580db…`（RC3 加 PR #102）。诊断那次的交接包副本里，`release-metadata.json` 的 wheel 哈希换成了诊断值。

| | 官方 RC3 wheel | 诊断 wheel |
|---|---|---|
| verify | **48 / 49** | **49 / 49** |
| 失败的用例 | `spmm`，all 模式 | 无 |
| spmm，all 模式的 dvalues / dRHS 非零数 | 0 / 4，0 / 12 | 4 / 4，12 / 12 |
| sdpa_math，all 对 only 的 dq / dk 最大差 | 2.5e-4 / 2.5e-4 | 3.7e-9 / 1.0e-9 |
| qualification | 未执行，verify 失败后脚本终止 | `validated = ["ascend910"]`，`errors = []`，只缺其余五套 |
| reject-bad-hash、reject-wrong-profile、disabled、gelu-tanh | 未执行 | 全部执行，结果见 runtime-fix |
| uninstall、restore | 通过，`cleanup = restored` | 通过，`cleanup = restored` |

- 官方 wheel 上其余 11 个算子在 only、all、context、spawn 四种模式全部通过，每种模式主消费者命中 6。
- **sdpa_math 在官方 wheel 上同样受 `square` 断链影响。** 它的损失里有 `prob.square().sum()`，全量启用下这一项的梯度丢失，all 模式的 dq、dk 与 only 相差 2.5e-4。差异落在交接包的容差内，所以用例没有报错。context 与 spawn 模式不注册 `square`，梯度与 only 相同。
- 官方 wheel 的诊断里没有 `autograd_companions` 字段，诊断 wheel 的 all 模式里有。

原包的逐步日志在 `installed-official/`，`ascend910.json` 是 48 / 49 的安装报告。

## 运行时修复的诊断复验

PR #102 在 wheel 运行时里为非原地 `aten::square` 补回输入梯度。带它的诊断 wheel 在官方 RC3 交接包的 `installed_checks.py` 上 verify 49 / 49，单环境复判 `validated = ["ascend910"]`，错哈希负例实际报 `Wrong wheel SHA256`。构建信息、逐步日志和范围限制见 [runtime-fix/README.md](../rc2_ascend910_round2_evidence_2026-12-18/runtime-fix/README.md)。

## 文件

每个目录是一次运行的 `evidence/` 原样副本，路径已替换为占位符。`<results>` 是结果父目录，`<venv>` 是独立构建环境，`<kit>` 是官方交接包的位置。

- `manage/`、`develop/`：`summary.json` 与逐步日志。
- `source-ascend910/`、`source-ascend910-c2-vllm/`：主 JSON 与逐 case 的 `*-source-case-*.json`。
- `upstream/`：`ascend910-upstream.json`。
- `installed-official/`：官方 RC3 wheel 的安装检查，`installed-summary.json` 与逐步日志。
