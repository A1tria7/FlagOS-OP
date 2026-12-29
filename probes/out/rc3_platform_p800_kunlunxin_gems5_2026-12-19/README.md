# FlagOS-OP 0.17.0rc3 平台验收证据（p800-kunlunxin-gems5）

issue #88 的完整运行证据，环境 `p800-kunlunxin-gems5`（FlagGems 5.0）。结论与逐项分析见[回传评论](https://github.com/FLAG-OP/FlagOS-OP/issues/88#issuecomment-7870113745)。

**本环境未达到本单范围。** 管理者、开发者草稿演练通过；源码回归 27 条中 24 条通过；使用者安装检查在未注入基线即失败，正向 37 条一条未能执行。候选源码与 wheel 未做任何改动。`p800-kunlunxin`（FlagGems 4.2）环境本节点没有可用容器，**阻塞未测**，见下文。

## 候选件与环境

| 项 | 值 |
|---|---|
| 候选 | `v0.17.0rc3`，源码提交 `58a5d02da90fc7b428e551655a2e2a8e5e044f8a` |
| 外层交接包 SHA256 | `edd91b802797b530e15f83c637a651828791d95be7e148093f9eb14f4a2e5fa2` |
| 源码 SHA256 | `7d0d128a08418d5958e5914979993bfafe163f656a3083acc5bbacbf3561a154` |
| wheel SHA256 | `d03bd6560518d282230b8bde6a3a4cfeb849ae1cbe834781d5fc0b3fcb87de49` |
| qualification SHA256 | `cdbdf9e39b00bd9391cfbdbd152d29d58ea766018a67645bbf31dc3a02fd4f1e` |
| 设备 | `P800 OAM` 98304 MiB；逻辑 0 号卡 = **物理 XPU2**（PCI `0000:1c:00.0`，`CUDA_VISIBLE_DEVICES=2`）；XMLIR 报告的设备名为 `GPU`，型号由 xpu-smi 同构清单确认（8 张 P800） |
| 驱动 | `/sys/module/kunlun/version = f46d26c3e458a2dcdd401f647aaf43f7ebc84542-changed`；xpu-smi 报告 Driver 5.0.21.47 / XPU-RT 5.13.0 |
| 软件栈 | Python 3.10.18、torch `2.9.0+cu129`、xmlir `1.0.0.1`（XMLIR--e557c4cf-dev+2026060515，XRE 5.13.0.0）、FlagGems `5.0.0`、Triton `3.0.0+f69a5406`、XTorch-Ops `0.1.2935+50a5d6a4`、vllm `0.20.2+empty`、vllm-plugin-fl `0.2.0+g38e7dbc`、transformers `4.57.6` |
| 执行环境 | 厂商容器内的一次性 venv（`--system-site-packages`），仅新增 build `1.6.1`、hatchling `1.33.0`；PyYAML 6.0.2、packaging 25.0、pytest 9.0.2 来自基础环境；pip 23.0.1；无预装 `flagos_op`。五步均以该 venv 解释器启动，安装与卸载只作用于该 venv |
| 执行日期 | 2026-12-19 |

`check-env`：三次带该步骤的运行均退出 0，9 项全部与环境锁一致。未下载、升级或替换任何厂商栈组件。

## 结果

| 目录 | 入口 | 退出码 | 结论 |
|---|---|---|---|
| `manage/` | `run.py manage p800-kunlunxin-gems5` | 0 | 通过 |
| `develop/` | `run.py develop p800-kunlunxin-gems5` | 0 | 通过 |
| `source/` | `run.py source p800-kunlunxin-gems5` | 1 | 27 条：24 passed、3 failed |
| `upstream/` | `run.py upstream p800-kunlunxin-gems5` | 0 | `completed-with-failures`，10 条探针 3 条失败（单列） |
| `installed/` | `run.py installed p800-kunlunxin-gems5 --disposable` | 1 | **未通过**：未注入基线失败，正向 37 条 0 条执行；`cleanup = restored` |
| `retest-source-spmm-device/` | 同 `source`，仅改一个因素 `SPMM_TEST_DEVICE=cuda:0` | 1 | 诊断复测，非正式：25 passed、2 failed |
| `retest-installed-patched-verifier/` | 同 `installed` 的 verify，仅给 `verify_installed.py` 打一个补丁 | 1 | 诊断复测，非正式：基线通过；only 7/9，all 0/9，context 0/9，spawn 0/9 |
| `fix-verification/spmm-fix-only/` | 同 `source`，源码叠加 #96 | 1 | 修复验证，非正式：25 passed、2 failed |
| `fix-verification/both-fixes/` | 同 `source`，源码叠加 #96 与 #97 | 0 | 修复验证，非正式：27 passed |

## 目录说明

`manage/`、`develop/`、`source/`、`upstream/`、`installed/` 是交接包 `run.py` 生成的独立运行目录下 `evidence/` 的副本：拷贝后先与运行目录 `diff -rq` 校验一致，再做路径脱敏（见文末），因此与原始件只差机器路径。`summary.json` 是入口摘要，`*.log` 与 `*.err` 是逐命令的标准输出与错误输出。

- `source/`：主 JSON（`p800-kunlunxin-gems5-source.json`）与 27 个选中 case 的 `*-source-case-NNN.json`；另外 48 条属 `p800-kunlunxin`，状态为 `not_selected`。
- `upstream/`：`p800-kunlunxin-gems5-upstream.json`，含 10 条探针与 `failed_probes`。
- `installed/`：`installed-summary.json` 与 `installed-checks/`（分步日志及失败的正向报告 `p800-kunlunxin-gems5.json`）。
- `run-console/`：五步与两次复测的控制台输出及退出码记录。
- `kit-download/`：交接包下载与两级校验的原始输出。
- `retest-*` 与 `diagnostics/`：**不属于交接包步骤**，不影响上表正式结论，说明见 [diagnostics/README.md](diagnostics/README.md)。
- `fix-verification/`：两项平台侧修复（#96、#97）叠加后的同款源码回归，说明见 [fix-verification/README.md](fix-verification/README.md)。

## 复现

```bash
sha256sum -c SHA256SUMS
PROFILE=p800-kunlunxin-gems5
RESULTS="$PWD/results/$PROFILE"
unset FLAGOS_OP_DISABLE GELU_P800_IMPL
CUDA_VISIBLE_DEVICES=2 python3 -I run.py manage "$PROFILE" --results "$RESULTS"
CUDA_VISIBLE_DEVICES=2 python3 -I run.py develop "$PROFILE" --results "$RESULTS"
CUDA_VISIBLE_DEVICES=2 python3 -I run.py source "$PROFILE" --results "$RESULTS"
CUDA_VISIBLE_DEVICES=2 python3 -I run.py upstream "$PROFILE" --results "$RESULTS"
CUDA_VISIBLE_DEVICES=2 python3 -I run.py installed "$PROFILE" --disposable --results "$RESULTS"
```

`python3` 为上述一次性 venv 的解释器。每次运行写入新的结果父目录。诊断脚本的参数见 [diagnostics/README.md](diagnostics/README.md)，`diagnostics/regen_diagnostics.sh` 可整体重跑。

## 4.2 环境（p800-kunlunxin）

本节点只有 FlagGems 5.0 容器，没有 4.2 共享镜像 `kunlunxin-p800-operator-runtime-v2` 的容器，容器内也无 docker CLI，无法自行拉起。本容器与 4.2 环境锁有 6 项不符（xtorch_ops、triton、flag_gems、vllm、vllm_fl、transformers），不能充当 4.2 环境，原始输出在 `diagnostics/p800-kunlunxin_lock_vs_gems5_container.txt`。4.2 的 48 项源码回归、11 个入口 45 项安装检查均未执行，管理检查导出的 4.2 源码计划见 `manage/source-plan.json`。

## 脱敏

- **路径**：机器绝对路径已统一替换为占位符。`<workdir>`：执行人的工作目录（含一次性 venv）；`<kit>`：交接包解压目录（含各次运行的 `results/`）；`<run-dir>`：下载目录；`<conda-env>`：厂商容器的基础环境；`<sandbox>`：源码回归的临时沙箱；`<tmpdir>`：临时文件；`<xmlir-build>`：XMLIR 错误信息自带的厂商构建路径（只替换前缀，文件名和行号保留）。样例命令里的脚本路径写作同目录的 `sample.py`。
- **保留的路径**：仓库自身文本里的路径（环境锁与设备 profile 注释中的 `/env/FlagGems`、`/models/random-qwen3-tiny`、`/workspace/random-llm-models/...`）和脚本 shebang（`/usr/bin/env`）原样保留，它们不是测试机路径。
- **路径之外**：已扫描全部文件，没有 IP 地址、令牌或口令、内部主机名、邮箱；出现的链接只有 github.com、docs.nvidia.com 和 fburl.com（PyTorch 报错信息自带）。各文件不记录环境变量、主机名或用户名。内核日志节选只保留物理 XPU1 的行。
- 未替换的原件留在测试机上，没有上传。
