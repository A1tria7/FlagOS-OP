# P800 单卡 TP=1 C2 基线初始化阻塞（2026-12-11）

> 本目录是环境诊断材料，不是 C2 PASS 证据。测试绑定提交
> `800ba43`，目标为昆仑芯 P800、真实 vLLM EngineCore 和
> `/models/random-qwen3-tiny`。

## 运行配置

| 项 | 值 |
|---|---|
| 服务器 | `<server>` |
| 容器镜像 | `harbor.baai.ac.cn/flagrelease-public/kunlunxin001-gems5.0.0-treenone-triton3.0.0-cx0.13.0-plugin0.2.0-vllm0.20.2-cp310-pt29-x64-v5.0.21.43:tele4` |
| 可见设备配置 | `CUDA_VISIBLE_DEVICES=2`、`XPU_VISIBLE_DEVICES=2` |
| vLLM 配置 | 单可见设备、TP=1、seed=`20260823` |
| FlagGems 开关 | `USE_FLAGGEMS=1`（由容器环境继承） |
| 运行阶段 | baseline；未启用 sigmoid 注入 |

## 现象和边界

- 本轮未出现 TP=2 的 `ncclCommInitRank` 错误，说明显式单卡 TP=1 已绕开
  2026-11-27 的分布式初始化阻塞。
- baseline 仅启动一个 `VLLM::EngineCore`，但约 20 分钟后仍未完成初始化或
  进入生成；设备保持约 166 MiB EngineCore 显存占用和 100% 利用率。
- 未生成 baseline JSON、注入 JSON 或 C2 Markdown 报告，注入阶段没有开始，
  因此不能判断 sigmoid C2 行为，也不能标记 C2 PASS/FAIL。
- 为避免继续占用共享设备，测试容器由测试人员主动停止。inspect 记录为
  `ExitCode=137`、`OOMKilled=false`；该退出码来自人工停止，不是 OOM 结论。
- 停止后的 `xpu_smi` 仍短暂显示相关进程，这是停止时刻快照，不能用作完成
  或精度证据。

## 当前分析

历史 P800 C2 成功命令明确使用 `USE_FLAGGEMS=0`，而本轮容器继承了
`USE_FLAGGEMS=1`。因此下一步先用相同模型、单卡 TP=1、相同 seed，显式设置
`USE_FLAGGEMS=0` 做有时限的 baseline-only 诊断；只有 baseline 成功后才运行
baseline/injected 双跑。该对照尚未完成前，不把本轮阻塞归因于 sigmoid 实现。

## 原始材料

| 文件 | 内容 |
|---|---|
| `container_inspect_after_stop.json` | 容器镜像、环境变量、启动/结束时间、退出状态 |
| `xpu_smi_after_stop.txt` | 人工停止时的设备和进程快照 |
| `git_status_after_stop.txt` | 远端工作树状态 |
| `captured_after_stop.txt` | 取证时间 |
| `container_main.log` | 容器主进程日志；本轮为空 |
| `generated_artifacts.txt` | 生成物清单；本轮为空，表明无 C2 结果产出 |

由于原远程命令的日志重定向没有形成有效原始日志，本目录不补造缺失输出；
结论仅采用 inspect、设备快照和生成物缺失这些可复核事实。
