# 分支头 8d4e05d2 的诊断预验证（2026-12-24）

关联 issue #86。#108 / #109 / #111 合入后，`release/0.17.0rc3` 分支头前进到 `8d4e05d2`。管理方统一构建前，本平台在本地对新分支头做了诊断预验证。**这是诊断，不是正式验收；正式 49/49 以管理方统一构建并发布的候选为准。**

## 结论

| 项 | 结果 |
|---|---|
| 维护者构建 | `build_ops_index.py --check`、`build_env_index.py --check`、`build_base_image_index.py --check`、`evidence_check.py`、`build_candidate.py --check` 全部退出 0（square 与 P800 两段在生成器里并存，页面重新生成后与提交一致） |
| 单测 | **956 passed、9 failed、9 skipped**。失败集与同步前一致（`test_dense_direct_route_cpu.py` 的 fp32 逐位一致断言，基线上同样失败）；#108 / #111 相关新用例（runtime、verify_installed、p800_csr_autograd、layer_norm 形状契约、release coverage）合计 **114 passed、1 skipped** |
| wheel | `0d2bc6905b87a7a03a81117db7ba6d1dd9e1309f4fd7124044823f37581546b2` |
| qualification | `68e08718c38e05c4932c851a161c2b3e4f4ac6bd620d18f6edc1314e3e0d4c9b` |
| 平台交接包 | `a6ae0544d307b8c2dbe5908993046b8dce1bd56e5a2bc6f12f645b927c78620d` |
| 源码包 | `67d88f1c56172fa68c1fcec99834224fdd19b3259237ed35764389450e9fb9ce` |
| 官方 installed（未改包、一次性 venv） | **49 / 49 passed**；qualification 单环境复判 rc=1（`validated` 含 ascend910、缺其余五套）；错 SHA、错 profile 拒绝；disabled 通过；`cleanup = restored` |

设备 `Ascend910_9382` 逻辑 0 号卡，环境与之前各轮相同（torch `2.10.0+cpu`、torch_npu `2.10.0`、FlagGems `5.3.5`、Triton `3.5.1`）。

## GELU fp32 tanh 的最大误差（管理方要求记录）

候选态（wheel `0d2bc690…`）补测：

| 输入 | 对 fp64 参考的最大绝对误差 |
|---|---|
| 验收脚本的 5 个 tanh 输入（-0.75, -0.1, 0, 0.2, 1.5） | **4.44e-08** |
| [-6, 6] 上 481 点 fp32 网格 | **3.79e-07** |

交接包回收工具的容差是 `atol=rtol=5e-4`，两项都比它低约三个数量级，**不是阈值问题**。候选态 `status()`：gelu `consumed, hits=2, failures=0`。误差文件见 `gelu-tanh-fp32-error.json`。

## `_efficient_attention_forward` 的 head_dim 边界复验（管理方要求复验）

两种模式、每个 head_dim 一个新进程（B=2、H=4、S=32、fp16、非 causal、dropout=0）：

| head_dim | 候选态（wheel `0d2bc690…`，#91 补齐生效） | 直调态（FlagGems 5.3.5 原样，无候选） |
|---|---|---|
| 4 | 通过，输出有限，六返回值 | CompileTimeAssertionFailure |
| 8 | 通过 | CompileTimeAssertionFailure |
| 16 | 通过 | 通过 |
| 128 | 通过 | 通过 |
| 192 | **MLIRCompilationError** | MLIRCompilationError |
| 256 | **MLIRCompilationError** | MLIRCompilationError |

- head_dim < 16 的编译失败只出现在直调态；候选态经 #91 的零填充补齐全部通过，验收消费者未做任何改动。
- **head_dim 192 / 256 的 MLIR 编译错误在候选上仍然存在**。它是 FlagGems / Triton 上游边界，不在小 head_dim 补齐范围内。最小复现：`probes/ascend910_efficient_attention_head_dim_boundary_probe.py --mode candidate --head-dims 192,256`（候选态）或 `--mode flaggems-direct`（直调态），固定版本即本页列出的栈。按管理方要求单独记录为支持边界，不阻塞 forward / C1 交付。

## 文件

- `installed/`：官方 installed 全流程 evidence/（`installed-summary.json`、`ascend910.json` 49/49 安装报告、逐步日志；路径已替换为占位符）。
- `hd_candidate.json`、`hd_flaggems_direct.json`：head_dim 边界探针原始输出。
- `gelu-tanh-fp32-error.json`：GELU tanh 误差探针原始输出。
- 探针：`../../ascend910_efficient_attention_head_dim_boundary_probe.py`。
