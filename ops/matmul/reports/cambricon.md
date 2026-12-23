# matmul 寒武纪 MLU590 平台报告

## 2026-12-23 · PR #82 复验

**按已核实证据保留 C1。** 直调、A1 和原生各通过 216 组黄金，三层通过。
这组完整结果来自设备上下文调整前的实现。调整后的候选已验证三种派发模式、
Triton 启动及独立性能。候选全量精度回执与真实引擎三跑结论仍待核对。

[精简证据与 SHA-256](cambricon_evidence/mlu590_pr82.json) ·
[输入规格](../goldendata/inputs_spec.yaml) · [性能分册](performance.md)

### 版本与证据边界

Git 基准为 `12442ab749368d0398a4d91fc96bc0611639b83c`，工作区有未提交修改。
算子与采集脚本收录于 `d3c8045`。下表列出同步 ZIP 的 SHA-256 前缀，文件和补丁的完整
摘要见精简证据。`snapshots_incremental` 的文件字段只列与上一行的差异，
ZIP 包含该轮全部本地改动，含新增文件。

| 快照 | ZIP 摘要前缀 | 已核实的范围 |
|---|---|---|
| HEAD | 无补丁 | `baseline01` 原生前后向、最小 Triton 与三层，`golden` 生成 CPU 黄金 |
| v02 | `55b743d891d4aed9` | `preopt` 逐项判卷与三层，`cpu01` CPU 回归。后端摘要为 `2680d7cdf0fe` |
| v03 | `b8c92d5dcb2718ca` | `engine03` 原生 vLLM 生成试跑 |
| v04 | `c25488e527fe76c6` | 后端改用 `torch.mlu.device`，摘要为 `de742f2e8af5`。`perf01` 三模式与候选参考 |
| v05 | `f41145476c15b863` | `inj01` 注入试跑，`perf02` 独立复采，`warn01` 定向复测。算子及计时脚本与 v04 相同 |
| v07 | `7519c0094b46fd5c` | 独立 C2 环境检查通过。`c202` 正式采集已启动，尚未核实最终退出码及离线复算 |

远程根目录为 `~/matmul-mlu590/artifacts/mlu82-20261223-1648/`。下文作业名均相对该目录。
完整作业保留 `command.sh`、`run.log`、`rc`、`git.head`、`git.status`、`source.patch`、
`source.sha256`、`added.sha256`，设备任务另存 `cnmon.before` 和 `cnmon.after`。
本次整理从已回传的终端输出和本地快照取数。SSH 中断后未能核对全部原始文件，
精简 JSON 不能代替逐样本记录或三跑原始分片。

### 两套软件环境

| 项目 | 算子 `mlu590` | 真实引擎 `cambricon-matmul-c2` |
|---|---|---|
| 镜像 | `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-cambricon-neuware4.7.2:2.1.2` | `cambricon-base/pytorch:v26.08.0-torch2.12.1-torchmlu1.34.1-ubuntu24.04-py312` |
| Image ID | `9ea0e3138915` | `bce98ce8bcda` |
| Python / torch | 3.12.13 / 2.11.0+cpu | 3.12.3 / 2.12.1+cpu |
| torch_mlu | 1.33.1+torch2.11.0 | 1.34.1+torch2.12.1 |
| Triton | 3.4.0+mlu2.1.1 | 3.4.0+mlu2.1.3 |
| CNRT / CNNL / CNNLExtra / CNCL | 7.7.2 / 2.2.14 / 2.4.0 / 1.30.8 | 7.7.3 / 2.2.18 / 2.5.0 / 1.30.10 |
| FlagGems | 5.3.5，源码树摘要 `3293cad85f1a` | 从算子镜像隔离引入的 5.3.5 |
| vLLM / vllm_mlu | 未安装 | 0.25.1+empty / 0.25.1+mlu0.16.0.pt212 |

算子软件包匹配 [mlu590 锁](../../../configs/env/mlu590.lock.yaml)。MLU590-M9 固件 v1.5.0，
驱动和 CNMON 均为 6.5.52，锁中分别为 6.2.29 和 6.5.48。已完成的算子与引擎试跑
均使用物理 0 号卡，PCI `0000:4F:00.0`，UUID `94003027-2300-0380-0000-000000000000`。
单卡可见，逻辑设备为 `mlu:0`。正式 C2 环境另核实物理 2 号卡 UUID
`25013027-2300-0380-0000-000000000000`。单卡挂载时容器中可见索引为 0，
按物理编号设为 2 时设备数为零。

原 [cambricon 锁](../../../configs/env/cambricon.lock.yaml) 要求 FlagGems 5.0.2，
实测 5.3.5。保留原锁，另记[独立环境](../../../configs/env/cambricon-matmul-c2.lock.yaml)。
环境检查仅证明版本与模型路径满足检查项。两套栈各自验收。

### 精度、三层与派发

`golden/golden/index.json` 共 24 个形状 × 3 个 dtype × 3 个种子。覆盖向量、
尾块、广播、转置、零步长、K=1、K=0、空维、全零输入和大幅值输入。
生成器保存每组的输出与两个输入梯度，判卷器先核 SHA-256，再对三项逐一检查。
非零参考使用最大绝对差除以参考最大绝对值，阈值 0.05。零参考的绝对容差为
FP32 1e-5，FP16/BF16 1e-2。

| v02 路径 | 通过 / 总数 | 跳过 | 三项合计最坏误差 | 逐项文件 |
|---|---:|---:|---:|---|
| backend | 216/216 | 0 | 0.007752 | `preopt/backend.json` |
| a1-backend | 216/216 | 0 | 0.007752 | `preopt/a1-backend.json` |
| native | 216/216 | 0 | 0.007407 | `preopt/native.json` |

A1 计数为 216。三项各自的最坏样本须回读逐项文件，当前只报告终端汇总值。
`preopt/run.log` 中 Kernel 72 项通过，最大误差 0.006135，确定性和输入敏感性哨兵通过。
Op 三模式各命中一次，CPU 隔离通过。Framework 为 BF16 mini-attention 的
QKᵀ 和 AV，12 次调用，输出、后续计算和梯度相对误差均为 0。

候选版本的 `perf01/dispatch.json` 通过真实 dispatcher 观测注册闭包、后端及
JIT 执行。探针运行在独立进程，计时进程不装探针。输入为 63×127 与转置的 127×65。

| 模式 | 实际键 | 注册命中 | 后端调用 | Triton 启动 | 回退 |
|---|---|---:|---:|---:|---:|
| grad | AutogradPrivateUse1 | 1 | 3 | 3 | 0 |
| no_grad | AutogradPrivateUse1 | 1 | 1 | 1 | 0 |
| inference_mode | PrivateUse1 | 1 | 1 | 1 | 0 |

训练输出、dA、dB 相对误差分别为 0.0002551、0.0003444、0.0004272。
另核对零 K 无启动、CPU 隔离及注销后键恢复。注册计数本身不能排除回退。

### 性能与真实引擎

历史归档 72 条 native、72 条 triton。当前 72 条 backend 与归档同名交集为零。
`perf02/historical.md` 的 72 OK 属于额外采集的 native，72 NEW 属于 backend。
`perf02/within.md` 同栈候选比较 143 OK、1 WARN、0 FAIL。定向复测 2 OK，
保留首轮 WARN 和共享卡干扰风险。详见[性能分册](performance.md)。

固定随机权重 Gemma3n，1,727,168 参数，seed 20261104，BF16，TP=1，eager，
3 个非空 prompt，每个生成 4 个 token。MLU 保留配置中的整数窗口，
仅在无残差且末维不连续时为融合 RMSNorm 整理输入布局。未在模型中额外插入 Matmul。
`engine03` 的 EngineCore PID 410 和 `inj01` 的 PID 572 均返回
`[[45,45,45,45],[167,167,167,167],[57,57,57,57]]`。
注入试跑观察到 Gemma3n 的 `AltUp.predict`、`compute_logits` 自然消费，
以及 `PrivateUse1`、`matmul_mlu` 和真实 Triton 启动。

**C2 暂不计入验收。** 这两次试跑的采样与记录项不同。正式结论需核对
`c202/accept/` 下三组独立进程、原生重复稳定性、各 PID 分片、正确性与计时窗口、
逐请求 token、完整 256 词表生成 logprob 最大差 ≤0.05、prompt logprob 最大差 ≤0.5，
以及同路径整段生成性能和离线复算。当前没有确认这些门禁全部通过，
也没有把引擎记为绕开目标算子的路由边界。

### 复核入口

以下命令在仓库根目录执行，`RUN` 指新输出目录，`GOLDEN` 指已生成的黄金目录。
复核已有数据时直接读取对应作业文件，保留原始输出。

```bash
python3 scripts/check_env.py --device mlu590
python3 ops/matmul/script/gen_golden.py --device cpu --out "$RUN/golden"
GOLDEN="$RUN/golden"
for impl in backend a1-backend native; do
  python3 ops/matmul/script/check_accuracy.py --profile mlu590 --impl "$impl" \
    --golden "$GOLDEN" --details "$RUN/$impl.json"
done
python3 ops/matmul/example.py mlu590
python3 ops/matmul/test/mlu_dispatch.py --out "$RUN/dispatch.json"
# 进入独立的 pytorch_infer 环境后，FLAGOS_MODEL_PATH 指向已校验模型
python3 scripts/check_env.py --device cambricon-matmul-c2 --require-model
python3 ops/matmul/test/real_model.py --profile cambricon-matmul-c2 \
  --model "$FLAGOS_MODEL_PATH" --tensor-parallel-size 1 --dtype bfloat16 \
  --timeout 400 --out-dir "$RUN/accept"
python3 ops/matmul/test/mlu_c2.py "$RUN/accept"
python3 ops/matmul/test/mlu_c2_negative.py "$RUN/accept"
```

---

## 2026-11-11 · 历史兼容性记录

寒武纪移植与复验：赵俊堯、张哲、张子煜、赵炳凯。
以下各节保留当时的环境、结论与待办，仅用于追溯。

### 1. 环境

| 项 | 实际值 |
|---|---|
| 日期 | 2026-11-11 |
| 团队 | 赵俊堯、张哲、张子煜、赵炳凯 |
| 服务器 / 容器 | `tza-0a06-ai01-em9` / `mlu-baseline` |
| profile | `mlu590` |
| 设备 | `mlu:0` |
| Python | 3.12.3 |
| PyTorch | 2.10.0+cpu |
| torch_mlu | 1.32.2+torch2.10.0 |
| Triton | 3.4.0+mlu2.0.3 |
| FlagGems | 5.3.5，源码路径 `/root/FlagGems-src/src` |
| commit | 基线 `4df994d` + 本地寒武纪兼容修改 |

说明：当前通用测试容器的 PyTorch、torch_mlu、Triton 和 Python
版本低于 `configs/env/mlu590.lock.yaml` 的锁定值，因此本报告是
兼容性验证证据，不等同于锁定环境的正式 PASS。

### 2. 设备与注册

多平台重构后，MLU 实现在 `kernel/backends/mlu590.py`，复用公共
`kernel/_shape.py` 的广播/向量/反向规则；测试和公共脚本通过
`platform=mlu590` 选择后端，不再直接导入 P800 适配模块。

| 项 | 结果 |
|---|---|
| `torch_mlu` 可导入 | PASS |
| MLU 设备可读回 | PASS，检测到 8 张 MLU |
| `mlu:0` 可用 | PASS |
| A1 dispatch key | `AutogradPrivateUse1` |
| `torch.matmul` 命中 | PASS，15 次 |
| 显式 `aten::matmul` 命中 | PASS |
| CPU 隔离 | PASS |

### 3. 正确性

| 层级 | 结果 |
|---|---|
| 最小矩阵乘前向 | PASS，`63×127 @ 127×65` 误差 `3.17e-4` |
| 最小矩阵乘 dA/dB | PASS，误差分别为 `3.43e-4`、`3.10e-4` |
| 完整 CPU 黄金 | PASS，直调 Triton 与 A1 各 `144/144` |
| 哨兵：确定性 | PASS |
| 哨兵：输入敏感 | PASS |
| 非整 tile shape | PASS |
| 零 K / 空输出 | PASS |
| 非连续输入 | PASS |
| 广播反向 | PASS |
| FP32 / FP16 / BF16 | PASS |
| kernel 最坏误差 | 前向 `6.26e-3`，反向 `7.41e-3` |
| A1 黄金最坏误差 | `7.41e-3`，命中 144 次 |

### 4. 三层测试

| 层 | 命令 | 结果 |
|---|---|---|
| kernel | `python3 ops/matmul/test/kernel_level.py mlu590` | PASS，144 组 |
| op | `python3 ops/matmul/test/op_level.py mlu590` | PASS，命中 15 次，最坏误差 `6.09e-4` |
| framework | `python3 ops/matmul/test/framework_level.py mlu590` | PASS，命中 2 次 |
| 一键三层 | `python3 ops/matmul/example.py mlu590` | PASS |

framework 输出和三个梯度相对误差为
`[3.18e-4, 7.28e-4, 7.04e-4, 2.87e-4]`。

### 5. 性能

| 项 | 实际值 |
|---|---|
| 测试日期 | 待填写 |
| 设备 / 卡号 | 待填写 |
| warmup | 20 |
| iterations | 不超过 100 |
| 进程隔离 | 是 |
| 记录数 | 144/144 成功，0 跳过 |
| 自研前向延迟范围 | `0.235–0.312 ms` |
| 原生前向延迟范围 | `0.040–0.099 ms` |
| 自研反向延迟范围 | `0.477–0.700 ms` |
| 原生反向延迟范围 | `0.171–0.306 ms` |
| 自研/原生几何平均 | 前向约 `5.14–5.31x`，反向约 `2.45–2.49x` |
| 计时前最大精度误差 | `5.0e-3` |
| BF16 A1 分发开销 | native `0.050356 ms`，direct `0.245296 ms`，A1 `0.278312 ms` |
| 基线 | `reports/cambricon_evidence/perf/baselines/mlu590.json` |

完整原始记录见
`reports/cambricon_evidence/results/perf/runs/mlu590/`。基线建立后的
`perf_compare` 是同轮记录的回读结果，不能替代第二次独立性能复跑；
独立复跑和共享机器波动检查仍待完成。

### 6. 问题与限制

1. FlagGems 5.3.5 将 `DeviceDetector` 移至
   `flag_gems.runtime.backend.device_finder`。算子已增加新旧路径兼容导入。
2. `torch_mlu` 的 A1 反向拦截点为 `AutogradPrivateUse1`。注册选择器已
   将 `cambricon` profile 的 `PrivateUse1` 统一提升到该 key。
3. 当前测试容器版本与 `mlu590` 环境锁不一致，正式合并前仍需在锁定栈
   复跑。
4. 当前自研 Triton 在小 shape 上明显慢于 MLU 原生实现。profiler 尚未
   分解 Python、注册、编译缓存、启动或 kernel 本体开销，因此只记录差距，
   不预先断言原因，本阶段不进行性能优化。

### 7. 结论

寒武纪 MLU 的功能、A1 注册、前向、左右输入梯度、应用消费者、
CPU 黄金回归和 144 条初始性能记录已完成。由于版本未完全匹配环境锁，
且尚无第二次独立性能复跑，暂不将 `cambricon` 登记为正式完整平台交付。
