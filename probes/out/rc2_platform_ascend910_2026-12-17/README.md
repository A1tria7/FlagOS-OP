# FlagOS-OP 0.17.0rc2 平台验收证据（ascend910）

issue #86 的完整运行证据。结论与逐项分析见[回传评论](https://github.com/FLAG-OP/FlagOS-OP/issues/86#issuecomment-7807674686)。

本环境**未达到本单范围**。候选源码与 wheel 未做任何改动。

## 候选件与环境

| 项 | 值 |
|---|---|
| 候选 | `v0.17.0rc2`，源码提交 `8380a014aa623ad9d5a587e08d56999fbe32a713` |
| 源码 SHA256 | `c69951af3b19c993bb4db11efb74026963fa555171d45e0700374aea6a1165d8` |
| wheel SHA256 | `94108610594867d3feb5342589adfaeeb4c793e9e6f39e96cca68920777d5e3d` |
| qualification SHA256 | `79a3c7bee44b94d807fefdea6166547c3c86d02a56e4126f7ccb2ccf6ec1d959` |
| 设备 | `Ascend910_9382`（910C），逻辑 0 号卡；npu-smi 26.1.1；CANN 9.0.0 |
| 软件栈 | Python 3.11.15、torch `2.10.0+cpu`、torch_npu `2.10.0`、FlagGems `5.3.5`、Triton `3.5.1`、vllm `0.20.2+empty` |
| 执行日期 | 2026-12-17 |

## 结果

| 目录 | 入口 | 退出码 | 结论 |
|---|---|---|---|
| `manage/` | `run.py manage ascend910` | 0 | 通过 |
| `develop/` | `run.py develop ascend910` | 0 | 通过 |
| `source-ascend910/` | `run.py source ascend910` | 1 | 15 条：14 passed、1 insufficient_evidence |
| `source-ascend910-c2-vllm/` | `run.py source ascend910-c2-vllm` | 1 | 27 条：25 passed、1 insufficient_evidence、1 failed |
| `upstream/` | `run.py upstream ascend910` | 0 | `completed-with-failures`，10 条探针 5 条失败 |
| `installed/` | `run.py installed ascend910 --disposable` | 1 | 正向 49 条：12 passed、37 failed；`cleanup = restored` |

## 目录说明

每个目录是交接包 `run.py` 生成的独立运行目录下 `evidence/` 的原样副本。`summary.json` 是入口摘要，`*.log` 与 `*.err` 是逐命令的标准输出与错误输出。

- `source-*/`：主 JSON（`ascend910*-source.json`）与逐 case 的 `*-source-case-NNN.json`。
- `upstream/`：`ascend910-upstream.json`，含 10 条探针与 `failed_probes`。
- `installed/`：`installed-summary.json` 与 `installed-checks/`（安装正向报告 `ascend910.json` 及分步日志）。
- `diagnostics/`：执行人为定位失败另跑的诊断，**不属于交接包步骤**，不影响上面任何结论。
  - `efficient_attention_head_dim.py` 与 `.txt`：不经过 wheel，直接调 FlagGems 5.3.5 的 `_scaled_dot_product_efficient_attention`；head_dim = 8 失败，16、32、64 正常。
  - `gelu_bwd_fp32_err_distribution.py` 与 `.json`：按候选 `ops/gelu/test/kernel_level.py` 的原式重复采样 gelu 反向 fp32 误差，每种模式 300 次。评论里的数字来自第一次采样（未落盘），本文件是第二次独立采样，结论一致。
  - `worker-repeat/`：用与验收相同的 `check_platform_source.py --worker` 命令路径把 `gelu` kernel 用例整条重复 12 次的原始输出，汇总见 `gelu_kernel_worker_repeat.tsv`。

## 复现

```bash
sha256sum -c SHA256SUMS
python3 -I run.py manage ascend910 --results "$RESULTS"
python3 -I run.py develop ascend910 --results "$RESULTS"
python3 -I run.py source ascend910 --results "$RESULTS"
python3 -I run.py source ascend910-c2-vllm --results "$RESULTS"
python3 -I run.py upstream ascend910 --results "$RESULTS"
python3 -I run.py installed ascend910 --disposable --results "$RESULTS"
```

每次运行写入新的结果父目录。`diagnostics/gelu_bwd_fp32_err_distribution.py` 的参数是解压后的候选源码根目录和采样次数；`diagnostics/efficient_attention_head_dim.py` 无参数。

## 脱敏

已扫描全部文件：没有 IP 地址、令牌或口令、内部主机名；出现的链接只有 github.com、fburl.com（PyTorch 报错信息自带）和 docs.pytest.org。文件中的 `/root/rc2/...` 与 `/tmp/...` 是测试机上的本地临时路径和解释器路径，为保持与评论所附 `summary.json` 一致，未做改写。
