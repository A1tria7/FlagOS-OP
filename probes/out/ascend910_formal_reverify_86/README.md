# #86 正式候选复验：预先固定的做法与通过标准

管理方在 [11:08 的说明](https://github.com/FLAG-OP/FlagOS-OP/issues/86#issuecomment-7990224061)里定下了流程：平台侧提交修复 PR 并固定 SHA，Release 由管理方在合入、统一构建和正式验收后创建。本目录是候选到位后的复验入口，现在还没有执行过，也没有结论。

- PR #102 已合入 `release/0.17.0rc3`，合并提交 `beccfe9`。固定 SHA、manifest 与 RECORD 的变化、测试命令和回退方法见 [PR #102](https://github.com/FLAG-OP/FlagOS-OP/pull/102)。
- **#107 已合入。** #102 直接改了生成文件 `docs/release.md`，合入后 `build_candidate.py --check` 在 `beccfe9` 和 `ea6481a` 上都退出 1，`build_platform_kit.py` 构建不出 qualification 包和交接包。#107 把那段文字并入生成器并补了一个单测；12-24 20:23 CST 合入（合并提交 `318b305`，树与 PR 头 `625b6e7` 相同）。从该树完整构建的参考哈希：wheel `a2b580db…`、qualification `4d6f8d8b…`、交接包 `8f185196…`、源码 `10e3be36…`；正式候选由管理方统一构建，哈希以发布页为准。
- 带 #102 的 wheel `a2b580db…` 是诊断件，不是候选。它在官方 RC3 交接包上的 49 / 49 只作诊断记录，见 [runtime-fix/](../rc2_ascend910_round2_evidence_2026-12-18/runtime-fix/README.md)。
- 待管理方指定新候选后，按本页执行一次，结果另存目录，不与本页混放。

## 候选来源

只用管理方指定的 GitHub Release 标签。开始前从 Release 页取源码提交、wheel 和 qualification 的 SHA256，运行后与本机实测逐项比对。交接包和 wheel 里的文件一个都不改；不改损失函数，不做选择性启用，不改注册表。出现失败时保留原始结果和首错，不做诊断性改包后重跑。

## 执行

```bash
bash formal_reverify_ascend910.sh <tag> <workdir>
```

入口脚本已对 `v0.17.0rc3` 做过不占设备的演练（`STOP_AFTER=extract`）：下载、SHA256SUMS 核对、环境记录、解包与内层目录解析、包内哈希核对全部退出 0；网络步骤带重试。正式运行不设 `STOP_AFTER`。

脚本按包内 README 的原命令依次执行，顺序固定：

1. 下载 `<tag>` 的全部附件，`sha256sum -c SHA256SUMS`。不符即停止。
2. 记录环境：`npu-smi info`、torch、torch_npu、Triton、FlagGems 版本、设备名和逻辑卡映射。单卡，逻辑 0 号卡。
3. 解压交接包，包内 `sha256sum -c SHA256SUMS`。不符即停止。
4. `run.py manage`、`develop`、`source ascend910`、`source ascend910-c2-vllm`、`upstream ascend910`。解释器带 build、hatchling、PyYAML、pytest，厂商栈不替换。
5. `run.py installed ascend910 --disposable`：在一次性 venv 里执行，先确认其中没有预装的 `flagos_op`。结束后核对厂商栈解释器里也没有残留。
6. 汇总每个运行目录的 `evidence/`。

每一步的退出码写在 `formal-reverify.log` 的 `exit[...]` 行里。脚本不判定通过与否。

## 通过标准

| 项 | 要求 |
|---|---|
| 来源 | 源码提交、wheel、qualification 的 SHA256 与 Release 页一致 |
| manage | 通过；本机重建的 wheel 与 qualification.zip 的哈希和发布件相同 |
| develop | 通过，各命令退出码符合包内预期 |
| source | `ascend910` 与 `ascend910-c2-vllm` 的 kernel、op、framework 三层全部 passed，`errors = []` |
| upstream | 10 条探针逐条记录。失败只作记录，不决定安装是否通过 |
| installed，verify | **49 / 49**：1 条零命中基线，12 个算子各有 only、all、context、spawn |
| 逐模式核对 | 每种模式的主消费者命中、输出、适用梯度齐全；context 与 spawn 的输出与 only 一致；all 对 only 的差在容差内 |
| installed，qualification | 单环境复判 `validated = ["ascend910"]`、`errors = []`，只缺其余五套 |
| reject-bad-hash | 用通过的自测报告做错哈希负例，实际报 `Wrong wheel SHA256` |
| reject-wrong-profile | 实际报 `Detected stack does not match requested candidate profile` |
| disabled | `FLAGOS_OP_DISABLE = 1` 下 `attached = false`，启用后 `operators = []` |
| gelu-tanh | `tanh_hits = 1`，`output_match = true` |
| uninstall 与 restore | `restored = true`，`cleanup = restored`；共享 site-packages 无残留 |

任何一项不符都按实际结果回传，不合并到"通过"里。

## 回传

原始 JSON、逐步日志、首错（如有）、命令、版本、设备映射、wheel 与 qualification 的 SHA256。归档前把执行机的绝对路径替换为占位符，再跑一遍敏感信息扫描。诊断件、原始包和正式复验分开存放。

## 与 dQ NaN 的关系

短序列 dQ NaN 是独立问题，按 [第二轮材料第 5 节](../rc2_ascend910_round2_evidence_2026-12-18/README.md)继续跟踪，不并入本页的通过标准。源码回归里 efficient_attention 的 kernel（S = 32）与 framework（S = 48）用例在反向对拍时经过同一条路径，所以每次复验都按实际次数报告这两个用例的结果，不复用旧记录。
