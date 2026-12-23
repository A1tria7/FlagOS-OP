# matmul 壁仞 Biren166M 平台报告

## 2026-12-23 · #82 阶段复验

**C1 通过，真实 C2 自动判定通过、待复审，独立算子性能 WARN。** 下方第 1 至 9 节保留早期实验口径。
[两版精度、三层及来源](biren_evidence/pr82/validation.json) ·
[48 项和全部复测](biren_evidence/pr82/perf.md) ·
[原基线](biren_evidence/biren_evidence/perf/baselines/biren.json)

两套单卡容器均使用现有镜像，宿主驱动和 SUPA 为 1.12.0，Python 3.10.12，
torch 2.8.0+cpu。计算设备均核对为唯一可见的 `supa:0`，禁用 CPU fallback。
C1 为物理 5（85:00.0），torch-br 1.11.0.20800+br1xx。
C2 为物理 1（05:00.0），torch-br 1.8.7.20800+br1xx，vLLM 0.21.0，
vllm-br 0.21.0+br1xx，transformers 4.57.5。两套环境分别加载 torch_br、
br_generator，通过各自的 check_env。FP16、Triton、FlagGems 限制不变。

### 正确性和路由

基准为 `12442ab749368d0398a4d91fc96bc0611639b83c` 加补丁，算子修订为
`1764604`。实验根目录 `~/matmul-biren/pr82-br-20261223-1759/runs/`。
各轮保留命令、退出码、源文件摘要和原始结果。快照含未交付的独立试验，
以清单中的逐文件 SHA-256 对应提交。两轮均用 `gold01` 的 CPU 216 组清单，
过滤 72 组不支持的 FP16。逐项核对 24 形状 × 2 dtype × 3 种子，未跳过支持项。

| 项目 | r01、r03 实测 |
|---|---|
| `c1suite01`、`c1suite03` | 直调和 A1 各 144/144，逐组检查输出、dA、dB，A1 各 144 次 |
| r03 最坏误差 | 输出 0.003953、dA 0.007353、dB 0.007752，见 JSON 的 worst |
| smoke | native 2/2、direct 14/14，三模式各 14 次 |
| 三层 | kernel 48/48 且确定性和敏感性通过，op 三模式计数各 1、二维后端调用 3/1/1，CPU 隔离与注销通过，framework 2 次，最大误差 9.454e-5 |

公共入口独立探针 `probe_old` 证实原 `impl="backend"` 已能注册，旧日志保留了请求名。
`probe_new` 用真实 BF16 输入验证推理派发 `PrivateUse1`、实现 `native`。
注册键为 `AutogradPrivateUse1`，兼容 `backend="torch"`。探针不计入引擎命中。

### 独立性能

原始 48 个 `.torch` ID 与两次完整复采的集合相等。后缀沿用原厂商组合实现命名，
实际入口是 backend。12 个非空形状、2 种 dtype、前向和双输入反向各一进程，
预热 20、迭代 100，沿用公共同步和计时策略。原基线标记为 `d93d6d6` 加未提交变更，
不能据此还原当时完整源码。12 月 9 日的两轮 JSON 与 13 条 WARN 的原件未在归档中找到。

| 轮次 | OK / WARN / FAIL / NEW | 观察 |
|---|---|---|
| brperf01 | 33 / 13 / 2 / 0 | large_input FP32 反向 +31.1%，matrix_vector FP32 前向 +33.8% |
| brperf02 | 3 / 10 / 2 / 0 | 全部 15 项复测，FAIL 转至 noncontiguous FP32 前向和 zero_input FP32 反向 |
| brperf03 | 47 / 1 / 0 / 0 | 单矩阵绕过广播、批次视图及切片后完整重采。batch_tail FP32 反向 2.412 ms，+27.8% |
| brperf04–06 | 每轮 2 / 0 / 0 / 0 | batch_tail 反向 2.134、2.093、2.124 ms，zero_input 反向 0.844、0.846、0.847 ms |

批量路径未应用单矩阵优化，尾块 WARN 未稳定复现。首轮失败项在 r03 分别为
+6.0% 和 −7.1%。保留原判定，未更新基线。共享宿主机的运行时波动未做因果归因。

### 真实生成与复核

[结构化结果](biren_evidence/pr82/c2.json) · [三组原始记录、日志和 PID 分片](biren_evidence/pr82/brc205.zip) · [离线复算](../test/biren_replay.py)

`brc205` 以退出码 0 完成。采集状态为 `completed`，自动判定为 `PASS`，
`acceptance_status=complete-pending-review`，待维护者复审。范围限于锁定的
`biren-c2-vllm`、单卡 BF16 和固定权重 Gemma3n。镜像未改动，三组进程使用
同一套[测试侧适配](../test/biren_c2.py)。该结论不覆盖未适配的原厂路径、其他模型或多卡。

- r09 以 `12442ab` 加未提交修改执行，跟踪文件补丁 SHA-256 为
  `cd73c40e5d8ff444342e40ee552db6102a65dfb9a86e36177310527ea15180ea`。
  另含当时新增的适配文件。结果中 19 个源文件的 SHA-256 与 `be8fffb` 的 Git 对象全部相同。
  r11 另核对更新的锁、复算工具及同一算子实现。测试不回填为提交后的运行。
- 使用 2,907,072 个固定随机参数，8 个查询头、4 个 KV 头，head_dim 128，seed 20261104。
  权重 SHA-256 为 `3beb8d655eec53af12d0e23d395a1605d262ed284f708fd5527dfbe9cdddcc90`。
  三个输入长度 4、11、29。每条贪心生成 4 个 token，忽略 EOS。各组输入与引擎参数见原始 JSON。
- 三次独立启动，提前设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，单卡进程内
  InprocClient / EngineCore / UniProcExecutor。两次基线 PID 1919、1969 均无注册或命中。
  仅 PID 2018 通过公共 sitecustomize 注册 Matmul A1。注册请求为
  `AutogradPrivateUse1`，实际推理键为 `PrivateUse1`，实现为
  `kernel.backends.biren.matmul_biren`，设备为 `supa:0`。
- PID 相同不足以证明执行位置。每次调用核对时间窗、EngineCore step、
  `vllm_br` worker 的 `execute_model` 和模型栈。原始栈均包含
  `gemma3n.py` 的 `Gemma3nAltUp.predict`。保留模型原有调用点，未增加探针。
  公共计数共 64 次，初始 8 次排除，生成 56 次与分片逐次吻合。再排除预热后有 48 次有效调用，
  全程零回退。按本批次实际 token 数区分 prefill 与 decode，形状为
  `[T,256,4] @ [T,4,4]`，T 分别为 44 与 3。

| 生成窗口 | 模型调用 | prefill / decode | 实际二维乘法 |
|---|---:|---:|---:|
| 预热 1 轮 | 8 | 2 / 6 | 106 |
| 正确性 1 轮 | 8 | 2 / 6 | 106 |
| 正式计时 5 轮 | 40 | 10 / 30 | 530 |

两次原生之间、注入与原生之间均为 3/3 条完全相同，输出分别为 45、19、57 各重复四次。
正确性窗口每对比较 3 × 4 × 256 = 3072 个有限生成 logprob，最大绝对差 0，阈值 0.05。
计入全部七个窗口，每对检查 21,504 个生成值和 287 个可用的 prompt 真实 token 值，
两类最大绝对差均为 0。prompt 的口径不计入全词表生成分母。

| 同路径 LLM.generate | 中位数 ms | token/s | CV |
|---|---:|---:|---:|
| 原生 | 156.115 | 76.253 | 1.49% |
| 原生复跑 | 159.543 | 74.683 | 1.23% |
| 注入 | 184.499 | 65.029 | 0.26% |

计时覆盖整次生成，含注入跟踪开销，排除模型加载、预热与正确性轮。
相对较快原生中位数慢 18.18%，按 `scripts/perf_compare.py` 默认 20% / 30% 分界
判 OK，距 WARN 约 1.82 个百分点。该数据不支持加速结论。独立算子全量复测仍为 WARN。

### 失败记录和适配范围

`brc201` 与 `brc202` 在独立开发副本中以固定 Gemma3n、TP=1、BF16 实际运行
进程内 EngineCore。两次原生生成均无注入，但 3 条序列均不一致，3072 个生成
logprob 最大绝对差 2.390617，大于 0.05。正确性 FAIL，注入轮被拦截。
固定 Python 哈希种子未解决。独立诊断观察到 attention 输入相同而输出不同，
调整 KV 布局后还观察到 AltUp 分片写入差异。诊断不作为正式 C2 证据。
保留上述失败。诊断后使用 block_size 128，修正 SUPA 的 RMSNorm 单位权重位置、
返回维数、RoPE 缓存布局、ReplicatedLinear 权重方向与 KV 输入维数。
AltUp 将分片视图具体化，按原公式逐片投影、归一化和求均值，避免原位写入。
`mathcheck01` 仅用 CPU 对照安装包原始 unembed，FP32/BF16 × 3/44 token
四组逐值相等。该对照只检查此处数学等价性。

`brc203` 的 prompt top-k=1 触发分片限制，改为完整 256 项后取真实 token。
`brc204` 虽输出一致，额外的辅助进程计数文件仍被拒绝。最终仅在进程内注册完成后
清除后继辅助进程的自动注入开关，保留单一 PID 分片要求。`c2cross01` 在 C2 容器
重新检查模型与环境，直调和 A1 各 144/144，A1 命中 144，输出、dA、dB 的最坏误差
分别为 0.003953、0.007353、0.007752。Windows 与容器均从原始输出复算成功，
16 个反例全部拒绝，包括错误 PID、仅预热、缺阶段、路由或计数错误、空输出和非有限值。

### 复现 C2

从单卡 C2 容器内仓库根目录执行。选择空闲物理设备，仅映射这一张卡并核实逻辑设备。
RUN 指向新的独立目录。复算命令也可单独在 CPU 环境执行。

```bash
source /usr/local/birensupa/br_container_tools/brsw_set_env.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" BRTB_ENABLE_SUPA_FALLBACK=0
export FLAGOS_MODEL_PATH="$RUN/gemma128" VLLM_ENABLE_V1_MULTIPROCESSING=0
python3 -c 'import torch, torch_br, br_generator; assert torch.supa.device_count() == 1; print(torch.supa.get_device_properties(0))'
python3 ops/matmul/test/prepare_c2_model.py --arch gemma3n --gemma3n-head-dim 128 --seed 20261104 --out "$FLAGOS_MODEL_PATH"
python3 scripts/check_env.py --device biren-c2-vllm --require-model
python3 ops/matmul/test/real_model.py --profile biren-c2-vllm --tensor-parallel-size 1 --dtype bfloat16 \
  --model "$FLAGOS_MODEL_PATH" --out-dir "$RUN/out" --ipc-root /tmp --timeout 360 --base-commit "$(git rev-parse HEAD)"
python3 ops/matmul/test/biren_replay.py ops/matmul/reports/biren_evidence/pr82/brc205.zip --negative
```

交叉精度复用 C1 的 CPU 黄金。将下节判卷命令改用 `--profile biren-c2-vllm`，
把 `--golden` 指向同一份清单，`--details` 写到独立结果目录。

### 复现 C1

从全新的实验副本根目录执行，设置 RUN 为本轮空目录。每次完整测量前归档旧结果。

```bash
source /usr/local/birensupa/br_container_tools/brsw_set_env.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" BRTB_ENABLE_SUPA_FALLBACK=0
python3 scripts/check_env.py --device biren
python3 ops/matmul/script/gen_golden.py --device cpu --out "$RUN/golden"
python3 ops/matmul/test/biren_smoke.py
python3 ops/matmul/example.py biren
for impl in backend a1-backend; do
  python3 ops/matmul/script/check_accuracy.py --profile biren --impl "$impl"     --dtype float32 --dtype bfloat16 --golden "$RUN/golden" --details "$RUN/$impl.json"
done
BASE=ops/matmul/reports/biren_evidence/biren_evidence/perf/baselines/biren.json
python3 scripts/perf_run.py --device biren --pattern ops.matmul. --list
python3 scripts/perf_run.py --device biren --pattern ops.matmul.
python3 scripts/perf_compare.py --device biren --baseline "$BASE" --out "$RUN/comparison.md"
```

壁仞移植与复验：赵俊堯、张哲、张子煜、赵炳凯。

## 1. 环境（以下为历史记录）

| 项 | 实际值 |
|---|---|
| 日期 | 2026-12-09 |
| 服务器 | `wz-server008` |
| 容器 | `tyanfeng-matmul-biren-c1-card3` / `tyanfeng-matmul-biren-c2` |
| 镜像 | `birensupa-pytorch:26.05...` / `birensupa-smartinfer-vllm:26.07.09...vllm0.21.0...` |
| 设备 | Biren166M，逻辑设备 `supa:0` |
| 可见卡 | 1 张，Bus `00000000:03:00.0` |
| 显存 | 65024 MB |
| Python | 3.10 |
| PyTorch | 2.8.0+cpu |
| torch_br | C1 `1.11.0.20800+br1xx`；C2 `1.8.7.20800+br1xx` |
| SUPA / Driver | 1.12 / 1.12.0 |
| Triton | C1 未安装；C2 安装 3.6.0，但没有可用 Biren backend |
| FlagGems | 当前运行时未安装 |

## 2. 设备与执行路径

- 设备类型是 `supa`，不是 `cuda` 或 `xpu`；
- dispatch key 为 `AutogradPrivateUse1`；
- C1/C2 均使用 A1 + `kernel/backends/biren.py` 厂商原生实现；
- `torch_br` 与 SDK 的 `br_generator` 共同注册 `supa` 设备；两者由
  `configs/devices/biren.yaml` 的运行时模块列表统一加载；
- FlagGems 未安装，Triton 没有可用后端，因此未声明二者通过。

因为通用 `mm/bmm` autograd 路径在部分形状上不可靠，Biren 后端使用
`torch.ops.supa.br_matmul_with_output` 作为计算原语。该接口已提示未来
迁移到 `br_fused_matmul_transpose`，属于后续维护项。

C2 镜像的 `torch_br 1.8.7` 会对融合 Linear 产生的 split-die 视图报
`SimplyMemCpyAsync`/`_matchExprByCostFunc` 错误；后端仅在这些已识别错误上
回退到同 dtype 的 ATen `mm/bmm` 原生分形态路径，不回退到 CPU。
2026-12-09 的 C1 最终精度、三层和 48 条性能复跑在 `1.11.0` 上完成；
C2 镜像的 `1.8.7` 上也做了一次支持 dtype 的 144/144 交叉复验。
11 月历史原始日志已在 `biren_evidence/`；12 月 9 日的复验日志与
性能 JSON 暂存在实测容器，等待后续连同 PR 一起整理入库。

torch-level 直调使用显式一阶 autograd 包装，反向复用同一形状规则计算
`dA`、`dB` 并归约广播维度；A1 再通过 `AutogradPrivateUse1` 接管
`aten::matmul`。空张量和零 K 不调用厂商 GEMM，避免读取零长度指针或
未定义内存。

## 3. 支持 dtype 完整精度矩阵

测试入口：`script/check_accuracy.py`。

覆盖：

- 24 种 shape × FP32/BF16 × 3 seed = 144 组；
- 2-D 非整 tile/regular 矩阵、向量点积、矩阵 × 向量、向量 × 矩阵；
- 批量矩阵、批量广播、非连续输入；
- 零 K、空 M/N/batch、零输入、大数、tiny 和 `K=1`；
- 每组前向、左输入梯度和右输入梯度；
- 直调及 A1 两条入口。

| 项目 | 结果 |
|---|---|
| platform backend 直调黄金 | 144/144 PASS |
| A1 黄金 | 144/144 PASS |
| A1 命中 | 144/144 |
| 最坏前向/双梯度相对误差 | 7.752e-3 |

FP16：

```text
STATUS_NOT_SUPPORTED:
For br10x, matmul input0 only support bf16 or fp32 or s8 or u8 now!
```

当前 Biren166M/BR10x 栈不支持 FP16 matmul，错误会以 `SIGABRT` 终止
进程，因此 FP16 在独立子进程中探测，并未记为通过。故完整范围是
FP32/BF16 `144/144`，不是三 dtype `216/216`。

## 4. 三层与应用消费者

| 层级 | 入口 | 结果 |
|---|---|---|
| 低层直调 | `check_accuracy.py --impl backend --profile biren --dtype float32 --dtype bfloat16` | 144/144 |
| A1 黄金 | `check_accuracy.py --impl a1-backend --profile biren --dtype float32 --dtype bfloat16` | 144/144，命中 144 次 |
| kernel | `test/kernel_level.py biren` | 48 项，确定性/输入敏感通过 |
| A1 op | `test/op_level.py biren` | 三种模式各 1 次；CPU 隔离通过 |
| framework | `test/framework_level.py biren` | 两次 matmul 命中；最大误差 `9.45e-5` |
| smoke | `test/biren_smoke.py` | 7 shape × FP32/BF16 直调 14/14；三种模式各 14 次命中 |

`biren_framework.py` 不使用 FlagGems GELU，改用 PyTorch GELU，并以
确定性 CPU 消费者作为输出和梯度基线；壁仞原生批量反向存在广播错误，
因此没有把故障的原生路径当作 A1 的正确性基线。

## 5. 明确边界

- FP16：BR10x 明确不支持，独立子进程退出码为 `-6`；
- 原生 1-D 向量：`torch.matmul` 报 matrix operands 至少 2-D，算子的
  形状整理路径覆盖该语义；
- Triton：C1 未安装；C2 虽安装 3.6.0，但没有可用 Biren backend；
- FlagGems：当前运行时 `find_spec("flag_gems")` 为 `None`，没有
  FlagGems 接入或共存证据；
- 原生批量反向：部分 broadcast shape 触发 BIREN SUDNN 广播错误，不计作
  通过，也没有作为 A1 的真实性判据。

边界探针：`test/biren_boundaries.py`。

## 6. 性能

当前 profile 登记平台 `backend` 性能入口；case ID 为兼容历史基线保留
`torch` 后缀。12 个非空 shape × FP32/BF16 ×
前后向共 48 条，每条独立进程、warmup 20、iters 100；48/48 成功、0 跳过，
计时前最大检查误差 `7.0e-3`。

| dtype | 方向 | 范围 ms | 中位数 ms |
|---|---|---:|---:|
| float32 | 前向 | 0.298–2.690 | 0.365 |
| float32 | 反向 | 0.715–5.471 | 0.800 |
| bfloat16 | 前向 | 0.283–2.420 | 0.350 |
| bfloat16 | 反向 | 0.683–5.006 | 0.772 |

BF16 `63×127 @ 127×65`：native `0.266696 ms`，direct
torch-level `0.380200 ms`，A1 `0.395256 ms`；A1 比直调多
`0.015056 ms`。2026-12-09 对原 48 条基线独立复跑，首次门禁为
1 FAIL / 12 WARN / 0 NEW；唯一 FAIL
`zero_input.float32.backward` 三次定向复测为
`0.974 / 0.980 / 0.980 ms`，最终为
**0 FAIL / 13 WARN / 0 NEW**。13 条 WARN 的涨幅为
`+20.2%` 至 `+26.8%`。该卡为共享设备，且未做 profiler 分解，
只登记回归波动，不声明优化收益。

可核实的原基线位于 `biren_evidence/biren_evidence/perf/baselines/biren.json`。12 月 9 日复跑的完整原件待补。

## 7. 复现

进入容器后：

```bash
source /usr/local/birensupa/br_container_tools/brsw_set_env.sh
cd /workspace/FlagOS-OP
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/test/biren_smoke.py
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/script/check_accuracy.py \
    --impl backend --profile biren --dtype float32 --dtype bfloat16
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/script/check_accuracy.py \
    --impl a1-backend --profile biren --dtype float32 --dtype bfloat16
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/test/op_level.py biren
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/test/biren_framework.py
PYTHONPATH=/workspace/FlagOS-OP:$PYTHONPATH \
  python3 ops/matmul/test/biren_boundaries.py
```

原始日志见 [biren_evidence](biren_evidence/)。

## 8. 真实 vLLM C2

`biren-c2-vllm` 使用独立容器和固定随机权重 Llama/GPT-2 checkpoint。
Llama baseline、重复和 injected 三次生成曾完成 token/logprob 逐位一致，
但没有 matmul trace。另有试验观察到 `torch_br 1.8` 与 `vllm_br` 在设备初始化、
`SUPARMSNorm` 或 dummy sampler 预热上的厂商栈问题。Gemma3n 和 GPT-2
探针均保留失败日志。

该结果不记为 C2 通过。后续仍需使用同一
模型、权重、输入重跑 baseline/injected，并在 worker 模型阶段确认 matmul
实际命中。

## 9. 12 月 9 日遗留项（历史）

1. Biren Triton backend 及 kernel 级验证；
2. FlagGems 接入和共存验证；
3. FP16 等待 BR11x 或后续 SDK 支持；
4. 原生批量反向稳定性及厂商接口迁移；
5. 原厂未适配路径的真实 vLLM C2。12 月 23 日的锁定适配路径另见本文开头。
