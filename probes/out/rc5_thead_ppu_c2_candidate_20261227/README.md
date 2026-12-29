# #87 正式验收归档：v0.17.0rc5 统一候选 · thead-ppu-c2（真武 810E）

[issue #87](https://github.com/FLAG-OP/FlagOS-OP/issues/87) 的正式验收原始证据。管理方复审结论见 [8146938263]（技术验收通过），本目录为唯一收尾项——证据归档。

## 候选来源与固定标识

| 项 | 值 |
|---|---|
| Release | [v0.17.0rc5](https://github.com/FLAG-OP/FlagOS-OP/releases/tag/v0.17.0rc5)（平头哥修复候选，2026-12-27） |
| 源码提交 | `release/0.17.0rc3` 合入提交 `b7ca2cad856ea90e63e660cc7337d78f909ed8f2`（含 #114 三项运行时修复同步、#117 GELU PPU 探针修复） |
| wheel | `flagos_op-0.17.0rc5-py3-none-any.whl`，SHA256 `6de07f89631dc5e60c1b7759b52d8647e29eccbb5368de38594e5eed0eb21117` |
| qualification | `flagos_op-0.17.0rc5-qualification.zip`，SHA256 `a4d0d190c4141274ce98dfb647eb087f3bc543452ac51c350a821aa5cf8c3b5b` |
| 平台交接包 | `FlagOS-OP-0.17.0rc5-platform-tests.tar.gz`，SHA256 `b692de385382f74f9d0827353ea5f3a30ce5842995e06de32f999b91a0df579b` |
| bundle | `SHA256SUMS` SHA256 `c576dccff4042ebd5c0c871651c615b21f38083c71527de798149804ee84fd36` |
| wheel 内 manifest | SHA256 `c19b034ea9f541d690ccb5fb0ff7065998029339ef9be778478cee9e21441706` |
| 内容核对 | runtime 含 `thead-ppu-c2` 伴生 + `_BOOL_INDEX_ADD_PROFILES` + `_NATIVE_FALLBACK_PROFILES`；linear `7e09b149…`（K<16 路由，main 同步版） |

## 执行环境

- 物理设备：PPU-ZW810E，单卡，`CUDA_VISIBLE_DEVICES=14` → 逻辑 `cuda:0`
- 环境锁：torch `2.11.0+v0.1.0.ppu2.1.0.oe`、FlagGems `5.4.0+g0d95c2092`、Triton `3.5.0+gitcc5446cf`、Python 3.12.3、profile `thead-ppu-c2`
- 解释器：官方口径 `python3 -I`；installed 步骤在无预装 flagos_op 的干净父环境执行

## 执行命令与退出码（均未修改官方脚本/包）

```bash
sha256sum -c SHA256SUMS                          # rc=0（四份产物逐字节核对）
python3 -I run.py manage   thead-ppu-c2 --results results/thead-ppu-c2   # rc=0
python3 -I run.py develop  thead-ppu-c2 --results results/thead-ppu-c2   # rc=0
python3 -I run.py source   thead-ppu-c2 --results results/thead-ppu-c2   # rc=0（27/27）
python3 -I run.py upstream thead-ppu-c2 --results results/thead-ppu-c2   # rc=0
python3 -I run.py installed thead-ppu-c2 --disposable --results results/thead-ppu-c2  # rc=0
```

`installed` 内部 13 个子步骤全部符合预期：clean-environment/preflight/pip-check/install/attached/verify/qualification(rc=1，单环境复判预期)/reject-bad-hash(rc=1)/reject-wrong-profile(rc=1)/disabled(rc=0)/gelu-tanh(rc=0)/uninstall/restore → `status=passed`、`cleanup=restored`。

## 结果摘要

| 项 | 结果 |
|---|---|
| verify（baseline + 11 算子 × only/all/context/spawn） | **45/45 passed**，`output_match` 全 TRUE（含数值与梯度一致性），逐算子命中数按模式记录 |
| source | **27/27**（#117 修复生效） |
| qualification | `validated=["thead-ppu-c2"]`、`errors=[]`、missing=其余五套、退出码 0 |
| 错误 SHA / 错误 profile / disabled | rc=1（Wrong wheel SHA256）/ rc=1（profile mismatch）/ rc=0（attached=False, operators=0） |
| GELU tanh | hits=1、consumed、output_match=True、max_diff 5.96e-08 |
| 卸载恢复 | uninstall/restore rc=0，**`cleanup=restored`** |
| 三项修复消费 | `companions.square={offered, [AutogradCUDA, CUDA]}`、计算图节点 `SquareBackward→AccumulateGrad`、梯度==2x/N 逐位；bool `index_add_` OR 语义正确；`native_fallbacks=["embedding_backward"]`、gather 行 4/4 逐位 |
| spawn 多进程 | verify spawn 组 11 项全过；embedding 七项探针（含 multiprocess）7/7 |

## 文件清单

- `evidence/installed-summary.json`、`evidence/summary.json`：官方 runner 汇总（状态、13 子步骤退出码、哈希）
- `evidence/installed-checks/thead-ppu-c2.json`：**45 项逐条记录**（每项 status/mode/hits/output_match/输出数值/梯度/环境）
- `evidence/installed-checks/`：qualification、reject-bad-hash、reject-wrong-profile、disabled、gelu-tanh、thead-ppu-c2.bad/wrong-profile 及各流程步骤 JSON
- `evidence/qualification-rc5.json`：单环境正式判定（validated/errors/missing）
- `evidence/logs-*.log`：runner 的环境核对、包完整性、installed 执行日志入口
- `verify-rc5.json`：qualification 包内 `verify_installed.py` 的独立直跑报告（45/45，先行核对件）
- `negatives/`：错误 SHA、错误 profile、disabled、GELU tanh 四项独立复验记录
- `consumption-probe-rc5.txt` / `rc5_consumption_probe.py`：三项修复真实消费探针输出与源码
- `thead_ppu_embedding_regress.json` / `thead_ppu_embedding_regress.py`：embedding 七项探针（重复索引/padding/梯度有限性/spawn 多进程/观测性）
- `log-run-*.txt`：五步 runner 的控制台日志

## 脱敏说明

- 全部文件不含凭据、令牌、密钥或内网地址（已扫描）。
- 日志与 JSON 中的 `/root/rc5-acceptance/...`、`/tmp/flagos-source-regression-*`、`/tmp/flagos_tiny_llama` 为执行机本地路径与临时目录名，属环境信息，非敏感数据，保留以维持证据可复核性。
- 设备信息仅含型号（PPU-ZW810E）与逻辑卡映射，不含序列号或租户信息。
- 历史轮次（rc2→r7 诊断、rc4 34/45 归因）见 #87 各回帖及其引用的历史 Release；本目录只收 rc5 正式验收。

## 关联

- 修复 PR：#104（RC2 线）、#114（RC3/统一候选线同步，commit `8f2602a`）
- 上游跟踪：FlagGems#12606（square 梯度、bool int1 原子、embedding_backward 引擎态 counts 缓冲）
- 4.2 环境兼容性：独立待定项，不影响本次 5.0/PPU-C2 验收（[8173201357]）
