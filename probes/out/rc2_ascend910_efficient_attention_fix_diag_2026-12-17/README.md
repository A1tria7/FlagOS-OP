# RC2 诊断包：efficient_attention 小 head_dim 修复的安装复验

关联 issue #86 与 PR #91。这是“诊断”留档，与 #90 的 RC2 原始证据、以及将来的正式候选复测分别存放。诊断 wheel 不是发布渠道。

## 结论

- 诊断 wheel 是 v0.17.0rc2 叠加 #91 的适配层修复。它在 910C 上的安装检查 verify **49 条中 48 条通过**，`_efficient_attention_forward` 的 only、all、context、spawn 四种模式全部通过。
- 首轮按交接包原逻辑运行。verify 返回非零后原脚本在 qualification 之前终止，所以 qualification、两项负例、禁用**没有执行**；只有卸载和还原在 `finally` 里执行并成功。PR #91 首版说明和 #86 的跟进评论里写这四项“均已执行并通过”，是错误的，以本目录为准。
- 另起命令补跑这四步（见“补跑”）：qualification **未通过**（`Failed self-test`）；错哈希反例返回 1，但原因同样是 `Failed self-test`，不是交接包预期的 `Wrong wheel SHA256`；错环境反例按预期被拒；禁用、卸载、还原通过。
- 剩下的 1 条是 `spmm` 的 all 模式两个梯度为零，原因是全量 `flag_gems.enable()` 下 `Tensor.square()` 的输出没有接入 autograd 图。复现见 #86 的第二轮材料。

## 哈希

| 对象 | SHA256 |
|---|---|
| 官方候选 wheel | `94108610594867d3feb5342589adfaeeb4c793e9e6f39e96cca68920777d5e3d` |
| 干净 v0.17.0rc2 worktree 重建的 wheel | `94108610594867d3feb5342589adfaeeb4c793e9e6f39e96cca68920777d5e3d`（与官方一致） |
| 诊断 wheel | `663e86be715b6f911cb5166b8fe3a772e0816d2ec200e5768fff60bf4174cff5` |
| 诊断 qualification 包 | `9c477d127f7c1a09a1259de1f8854b470e763ba360a14b78573975729b5d7fc7` |
| 诊断包内 `flagos_op/manifest.json`（复判器输出） | `cd4f437e087265030e5055bbc2adbbb2387c2f3da53231b21af2d76f490f2019` |
| 诊断 wheel 内的适配层源码（#91 提交 `4a6367e` 的 `ops/efficient_attention/kernel/ascend910.py`） | `6ca52f42a523f6e89b122adc31e9c8395dddf31bca09f73e2e618427074a08d2` |
| 候选 v0.17.0rc2 的同一文件（main 相同） | `292805e9547c14dffbcdc2841915a670cb3bba15cebcdf502900f0074d57b340` |

诊断 wheel 与官方 wheel 的 58 个成员里只有三处内容不同：`flagos_op/ops/efficient_attention/kernel/ascend910.py`，以及由它派生的 `flagos_op-0.17.0rc2.dist-info/RECORD` 和 `flagos_op/manifest.json`。

## 命令与退出码

构建（独立 venv，build 1.6.1、hatchling 1.33.0、PyYAML 6.0.5）：

```bash
git worktree add --detach /tmp/opencode/rc2-clean v0.17.0rc2
( cd /tmp/opencode/rc2-clean && python -m build --wheel --no-isolation )            # 退出 0，哈希与官方一致
git worktree add --detach /tmp/opencode/rc2-fix v0.17.0rc2
cp <#91 的 ascend910.py> /tmp/opencode/rc2-fix/ops/efficient_attention/kernel/ascend910.py
( cd /tmp/opencode/rc2-fix && python -m build --wheel --no-isolation                # 退出 0
  && python scripts/build_candidate.py --wheel dist/flagos_op-0.17.0rc2-py3-none-any.whl )   # 退出 0
```

首轮（全新可丢弃 venv，`flagos_op` 未预装）：

```bash
python3 -m zipfile -e flagos_op-0.17.0rc2-qualification.zip /tmp/opencode/rc2fix-qual
( cd /tmp/opencode/rc2fix-qual && sha256sum -c SHA256SUMS )                          # 8 项 OK
python -I wrapper/installed_checks_diag.py --profile ascend910 \
    --qual /tmp/opencode/rc2fix-qual --out <结果目录> --disposable                   # 退出 1；cleanup = restored
```

首轮各步退出码（`first-run/installed-summary.json`）：clean-environment 0、preflight 0、pip-check 0、install 0、attached 0、**verify 1**、uninstall 0、restore 0。verify 的报告是 `first-run/installed-checks/ascend910.json`（48/49）。

补跑（同一个 venv，诊断 wheel 已卸载）：

```bash
python -I remaining-steps/run_remaining_steps.py <输出目录>                           # 退出 0；cleanup = restored
```

| 步骤 | 退出码 | 结果 | 日志 |
|---|---|---|---|
| clean-environment | 0 | 无预装 | `remaining-steps/clean-environment.json` |
| install | 0 | 装入可丢弃 venv | `remaining-steps/install.json` |
| attached | 0 | `attached=True`，设备 Ascend910_9382 | `remaining-steps/attached.json` |
| qualification | 1 | **未通过**：`validated=[]`，六个 profile 都在 `missing`，`errors` 为 `<报告>: Failed self-test` | `remaining-steps/qualification.json` |
| reject-bad-hash | 1 | 被拒，但 `errors` 是 `Failed self-test`；没有出现 `Wrong wheel SHA256` | `remaining-steps/reject-bad-hash.json` |
| reject-wrong-profile | 1 | 按预期被拒：`Detected stack does not match requested candidate profile` | `remaining-steps/reject-wrong-profile.json` |
| disabled | 0 | `FLAGOS_OP_DISABLE=1` 下集成脱离 | `remaining-steps/disabled.json` |
| uninstall | 0 | | `remaining-steps/uninstall.json` |
| restore | 0 | `restored: true` | `remaining-steps/restore.json` |

qualification 与 reject-bad-hash 用的是首轮那份 48/49 报告。错哈希反例只把报告里的 `wheel_sha256` 换成全零。报告本身不通过时复判器停在自检，所以“错哈希被拒”这条路径要等有 49/49 的报告才能单独演示。

## 脚本差异

- `wrapper/installed_checks_diag.py`：交接包 `installed_checks.py` 的 `main()` 原样调用，只把它固定的 wheel 哈希换成诊断 wheel 的哈希。其余步骤、命令串、环境变量和清理逻辑都没有改动。
- `remaining-steps/run_remaining_steps.py`：只调整步骤顺序，不重复 preflight、pip-check 和 verify。它复用交接包里的 `qualification_args`、`RESTORE` 源码和 install、attached、disabled、uninstall 的命令串。还原检查对比的是首轮安装前记录的原生结果与分发表哈希。

## `_efficient_attention_forward` 四种模式的命中与输出

输入 `(1, 4, 2, 8)` 的 BSHD fp32，`custom_mask_type=0`。参考为 CPU float64 数学前向。四种模式的数值完全相同。

| 模式 | 结果 | 主消费者命中 | 推理命中 | 注册状态（总命中 / 失败 / 回退） | 输出一致性 |
|---|---|---|---|---|---|
| only | passed | 6 | 1 | consumed（7 / 0 / 0） | 一致 |
| all | passed | 6 | 1 | consumed（7 / 0 / 0） | 一致 |
| context | passed | 6 | 1 | context_exited（7 / 0 / 0） | 一致 |
| spawn | passed | 6 | 1 | consumed（7 / 0 / 0） | 一致 |

输出：

| 返回项 | 形状与类型 | 值 |
|---|---|---|
| output | `(1, 4, 2, 8)` fp32 | `-0.031829, 0.001519, 0.034660, 0.063111, 0.083019, 0.091692, …` |
| logsumexp | `(1, 2, 4)` fp32 | `1.398032, 1.399467, 1.399187, 1.397229, 1.397803, 1.399188` |
| philox_seed、philox_offset | 标量 int64 | 元数据（dropout 为 0，内容未规定） |
| max_seqlen_batch_q、max_seqlen_batch_k | int | 4、4 |

消费者的汇总输出（`consumer_output`）为 `0.00426`。原始记录在 `first-run/installed-checks/ascend910.json` 中 `operator` 为 `efficient_attention` 的四条用例里。

## 短序列反向 dq NaN：固定配置对照与已知限制

探针 `probes/ascend910_efficient_attention_bwd_short_seq_probe.py` 只用 FlagGems 5.3.5 的函数，输出在 `probes/out/ascend910_efficient_attention_bwd_short_seq_probe_2026-12-18.json`。

**需要更正的一点。** #86 跟进评论和 PR #91 首版说明写过“固定配置可确定性复现：S = 16 / 17 / 32 / 48 配 BLOCK_M = 64 全部 NaN”。这个说法不成立。同一组固定配置在不同时间的结果不同：

| 时间 | 固定配置 | 观测 |
|---|---|---|
| 12-17 23:14–23:20 | S = 32，BLOCK_M 为 64 或 128 的 5 个配置 | fp16、fp32 全部 dq NaN |
| 12-17 23:14–23:20 | BLOCK_M = 64，S = 16 / 17 / 32 / 48 | 全部 dq NaN |
| 12-17 23:14–23:20 | BLOCK_M = 64 或 128，S = 64 / 96 / 127 / 128 | 正常 |
| 12-18 首轮 | BLOCK_M = 64，S = 32 / 48 | fp16 NaN，fp32 正常 |
| 12-18 首轮 | BLOCK_M = 32，S = 16 | fp16 部分 NaN（1232 / 2048） |
| 12-18 首轮与归档轮 | 其余格点，以及不固定配置的 15 次 | 正常 |
| 12-18 复跑 12-17 的同一批命令，各 3 次 | 全部 | 全部正常 |

12-17 与 12-18 首轮的数字转录自当时的执行输出，原始 JSON 没有单独保存；归档轮的 JSON 是最终那次 33 格全部正常的结果。

目前能确定的：

- 故障只出现在 dQ，dK、dV 和前向一直正常； NaN 时是整块或大块。
- 同一进程内多次调用结果一致，不同进程之间不一致。
- 不固定配置时的失败率随时间大幅变化：12-17 约 22:30 到 23:25 之间，kernel 用例 10 次里失败 9 次；12-18 归档轮 15 次全部正常。
- 没有观察到 S ≥ 64 出现 NaN，但样本有限，不能当作边界。
- 已排除：HBM 位错误（计数为 0）、设备负载（空闲）、遗留进程、Triton 磁盘缓存、同步启动模式。

尚未确定的：触发条件。它不是“序列长度 + 配置”的确定函数，限制 autotune 配置也不能可靠规避（12-18 首轮 BLOCK_M = 32 出现了部分 NaN）。

对 #91 的影响：新增的反向对拍用 S = 128，这只是避开了目前观察到出问题的长度区间，不是修复，也不保证稳定。现有 kernel 层反向对拍（S = 32）和 framework 层（S = 48）在故障活跃期间会间歇失败。该问题在 #86 单列，由框架侧跟进，不是本 PR 的合入条件。

## 文件

- `first-run/`：首轮的 `installed-summary.json` 与 `installed-checks/` 八份分步日志，其中 `ascend910.json` 是 48/49 的安装报告。
- `remaining-steps/`：补跑驱动与九份分步日志、`remaining-summary.json`。
- `wrapper/`：首轮用的哈希替换包装器。
- `qualification/`：诊断 qualification 包的 `SHA256SUMS`，以及包与 wheel 的哈希。二进制本身不入库。
