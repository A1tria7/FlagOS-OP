# RC4（v0.17.0rc4）正式 49/49 复验（2026-12-26）

关联 issue #86。按 [8093652278] 与 [8094242395] 的清单，对管理方统一候选 **v0.17.0rc4** 执行了预注册入口 `formal_reverify_ascend910.sh v0.17.0rc4`（[ascend910_formal_reverify_86/](../ascend910_formal_reverify_86/README.md)）的全部步骤。**本页是正式验收回传，不再是诊断。** 平台侧没有创建任何 Release。

## 候选与环境

| 项 | 值 |
|---|---|
| 候选 | [v0.17.0rc4 预发布](https://github.com/FLAG-OP/FlagOS-OP/releases/tag/v0.17.0rc4)，构建自 `release/0.17.0rc3` 合入提交 `3dd5a793bd137882eeb4071727a3a4b6f9c101bd` |
| wheel | `flagos_op-0.17.0rc4-py3-none-any.whl`，`653db490b52e65722752c6cfc059dbe24b62d3dc1ce803df15f9fbea0542b1e4` |
| qualification | `8de8714e4af6b84eac2fd73814ba0a5afdfc453c6e84d22685f14567da56d11b` |
| 平台交接包 | `f60fcaaeb88743a995872ed84808e11d89baad85f0ad6f28f71e98fba529f18d` |
| 源码包 | `88ae5ea73b946f20820b1444fca4c823f06ac15f7b6bf7e4ca38faa8a3e7afb9` |
| profile | `ascend910`（vendor `ascend`、设备型号 `910_9382`，即 `Ascend910_9382`） |
| 设备映射 | `ASCEND_RT_VISIBLE_DEVICES` 未设置，`npu:0` = NPU 0 的 0 号芯片，单卡 |
| 栈 | Python 3.11.15、torch `2.10.0+cpu`、torch_npu `2.10.0`、FlagGems `5.3.5`、Triton `3.5.1`、npu-smi 26.1.1、CANN 9.0.0 |

先 `sha256sum -c SHA256SUMS`（外层与包内各一次，全部 OK），`release-metadata.json` 的源码提交与 Release 页一致。

## 五步结果（官方脚本逐字节未改）

| 步骤 | 命令 | 退出码 | 结果 |
|---|---|---|---|
| manage | `python3 -I run.py manage ascend910 --results <results>` | 0 | 通过；本机重建的 wheel 与 qualification 的 SHA256 与发布件**逐字节一致**（`653db490…`、`8de8714e…`） |
| develop | `python3 -I run.py develop ascend910 --results <results>` | 0 | 通过 |
| source | `python3 -I run.py source ascend910 --results <results>` | 0 | **15 / 15 passed**，`errors=[]` |
| source | `python3 -I run.py source ascend910-c2-vllm --results <results>` | 0 | **27 / 27 passed**，`errors=[]` |
| upstream | `python3 -I run.py upstream ascend910 --results <results>` | 0 | 10 条探针 **5 条失败**，与 RC2/RC3 相同（torch_npu 对三个注意力入口的 CPU 回退、`flash_api` 的设备串判断），按惯例与平台算子验收分开记录 |
| installed | 一次性 venv，`python3 -I run.py installed ascend910 --disposable --results <results>` | 0 | **49 / 49 passed**，`cleanup=restored` |

`summary.json`、逐项 JSON、逐步日志与退出码都在 `evidence/` 下（路径已替换为占位符）。

## installed 明细：49 / 49

基线 1 条零命中（hits=0）；12 个算子 × only、all、context、spawn 全部 passed。每种模式的主消费者命中都是 6，paired 入口（sdpa、sdpa_math、efficient_attention、linear、matmul、softmax、_softmax）另有推理命中 1；embedding、gelu、spmm 只登记 Autograd 键，推理模式保留原生路径，与清单一致。所有用例 `output_match = true`，shape/dtype/数值/适用梯度齐全，context 退出后的原生快照与 spawn 隔离均符合预期。

单环境复判（qualification）：`validated = ["ascend910"]`、`errors = []`、`missing` 恰为 cambricon、mlu590、p800-kunlunxin、p800-kunlunxin-gems5、thead-ppu-c2（退出码 1 为该步预期）。负例：错哈希实际报 **`Wrong wheel SHA256`**；错 profile 实际报 `Detected stack does not match requested candidate profile`；`FLAGOS_OP_DISABLE=1` 下 `attached=false`；卸载后 `find_spec` 为 None，恢复任务前状态，**`cleanup=restored`**；共享解释器无残留。

all 模式诊断里 `autograd_companions.square = {state: offered, keys: [AutogradPrivateUse1, PrivateUse1]}`——#102 的伴生在 RC4 中按 ascend910 门控生效。

## GELU fp32 tanh 误差（单列）

候选态补测（wheel `653db490…`）：验收脚本的 5 个 tanh 输入对 fp64 参考最大绝对误差 **4.44e-08**；[-6, 6] 上 481 点 fp32 网格 **3.79e-07**。工具容差 `atol=rtol=5e-4`，两项低约三个数量级，**不是阈值问题**。`gelu-tanh` 步 `tanh_hits=1、output_match=true`。原始输出 `gelu-tanh-fp32-error.json`。

## head_dim 192 / 256 边界（单列）

候选态（RC4 wheel）逐进程复验：4 / 8 / 16 / 128 全部通过（4 / 8 经 #91 的零填充补齐，六返回值、输出有限）；**192 / 256 仍为 `MLIRCompilationError`**，与 12-24 诊断轮一致，属 FlagGems / Triton 上游边界。最小复现：`probes/ascend910_efficient_attention_head_dim_boundary_probe.py --mode candidate --head-dims 192,256`（直调态对照 `--mode flaggems-direct`，见 12-24 诊断目录），固定版本即本页所列栈。按管理方要求单列为上游支持边界，不阻塞 forward / C1，不扩大测试范围。

## 4.2

`4.2` 是昆仑芯 P800 的第二套环境（[#88](https://github.com/FLAG-OP/FlagOS-OP/issues/88) 单列），不适用于 ascend910，未与本项目结果混合。

## 说明

- 上游探针原始 JSON 里含 PyTorch 自带的 `fburl.com` 提示文本（库告警原文），原样保留。
- 归档内执行机路径已替换为占位符（`<workdir>`、`<venv>`、`<sys.prefix>`、`<kit-source-dir>`、`<home>`）。
- 本轮未创建任何 Release；NaN 探索维持"跨租户显存变化下的环境相关风险"结论，未新增实验。

## 文件

- `evidence/`：六个运行目录的 `evidence/` 原样副本（manage / develop / source-ascend910 / source-ascend910-c2-vllm / upstream / installed）。
- `hd_candidate_rc4.json`：head_dim 边界探针（候选态）原始输出。
- `gelu-tanh-fp32-error.json`：GELU tanh 误差探针原始输出。
- `release.json`：RC4 Release 的 API 元数据（资产名、大小、digest）。
- `formal-reverify.log`：入口脚本的逐步退出码。
