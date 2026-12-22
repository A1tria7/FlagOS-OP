# P800 单卡 TP=1、USE_FLAGGEMS=0 基线诊断（2026-12-12）

> 本目录是 C2 baseline-only 环境诊断材料，不是 C2 PASS 证据。诊断使用
> 昆仑芯 P800 XPU 3、真实 vLLM EngineCore、提交 `800ba43` 加本次未提交的
> C2 配置记录改动。

## 配置

| 项 | 值 |
|---|---|
| 服务器 | `<server>` |
| 模型 | `/models/random-qwen3-tiny` |
| 可见设备 | `CUDA_VISIBLE_DEVICES=3`、`XPU_VISIBLE_DEVICES=3` |
| vLLM | TP=1、逻辑 `cuda:0`、seed=`20260823` |
| FlagGems 开关 | `USE_FLAGGEMS=0` |
| 阶段 | baseline-only；明确清除注入环境变量 |
| 时间限制 | 420 秒；随后最多 30 秒终止 |

## 结果

| 阶段 | 结果 | 证据 |
|---|---|---|
| 权重加载 | 完成 | `Loading weights took 0.04 seconds` |
| EngineCore 初始化 | 完成 | `init engine ... took 26.33 s` |
| prompt 渲染 | 完成 | `2/2` |
| prompt 生成 | **超时** | 420 秒内保持 `Processed prompts: 0/2` |
| baseline JSON | 未生成 | 目录中不存在 `baseline.json` |
| 退出 | `124` | GNU `timeout` 的超时退出码 |

与 2026-12-11 的 `USE_FLAGGEMS=1` 对照相比，本次成功完成权重加载、KV
cache、warmup 和 EngineCore 初始化，说明显式关闭 FlagGems 改变并改善了
初始化阶段行为。但最小生成仍未返回，因此 baseline 仍未完成，不能继续运行
injected，也不能标记 C2 PASS。

超时时 EngineCore 为运行态（`Rl`），约占 196% CPU 和 20104 MiB XPU 显存；
没有 OOM 记录。runner 到时退出后 EngineCore 子进程仍留在隔离容器中，因此先
保存快照，再停止本次独立容器。容器最终 `ExitCode=137`、`OOMKilled=false`；
该 137 来自人工停止隔离容器，不是 OOM 或算子失败结论。

日志中的 `vllm._C` 缺失警告没有中止加载流程，随后仍完成 EngineCore 初始化；
当前材料不足以把生成超时归因于该警告、设备、vLLM 插件或 sigmoid。由于本轮
仅运行未注入的 baseline，故障发生在 sigmoid 注入之前。

## 原始材料

| 文件 | 内容 |
|---|---|
| `run_baseline_diagnostic.sh` | 可复现命令、环境和时间限制 |
| `baseline_runner.log` | 完整 baseline stdout/stderr |
| `started_at.txt` / `finished_at.txt` | 运行时间边界 |
| `exit_code.txt` | `124` 超时退出码 |
| `container_processes_at_timeout.txt` | 超时时容器进程状态 |
| `xpu_smi_at_timeout.txt` | 超时时设备占用快照 |
| `container_inspect_before_stop.json` | 停止前镜像、环境和容器配置 |
| `container_inspect_after_stop.json` | 人工停止后的容器状态 |

## 当前结论

1. 显式单卡 TP=1 已避开原 TP=2/NCCL 初始化错误。
2. `USE_FLAGGEMS=0` 已使 EngineCore 初始化完成，但不能解决首批生成不返回。
3. 当前阻塞属于未注入 baseline 的 vLLM/P800 运行时路径，尚无证据指向 sigmoid。
4. 在 baseline 能稳定生成结果前，不重复运行 injected 或完整 C2 双跑。
