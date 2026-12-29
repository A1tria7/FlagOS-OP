# RC2 #86 第二轮材料：上游问题最小复现、FlagFix 检索与 Triton 探测证据

关联 issue #86。本目录与 #90（RC2 原始证据）、#91 的诊断包分别存放。第 1 到 3 节只用 FlagGems 5.3.5 或工具自身，不经过候选包；第 5 节的修复后小训练步按复审要求使用官方候选 wheel。只记录，不判定。

2026-12-22 按管理方复审补了三部分：`square-fix/`（分组对照、补丁、修复后小训练步）、第 5 节的短序列 dQ NaN 跟踪、第 6 节的路径脱敏说明。

2026-12-23/24 补第 7 节：短序列 dQ NaN 的继续跟踪（含同芯片并发负载对照），以及候选复验的预先固定入口 `../ascend910_formal_reverify_86/`。

## 1. 全量 `flag_gems.enable()` 下 `Tensor.square()` 的反向断链

交接包 spmm 消费者的 loss 是 `out.square().mean()`，all 模式是全量 `flag_gems.enable()`，所以 `spmm` 的 all 模式两个梯度为零。

- 脚本：`probes/ascend910_flaggems_square_autograd_probe.py`。输入固定，分“原生”和 `flag_gems.enable()` 两个状态各跑一遍。
- 输出：`probes/out/ascend910_flaggems_square_autograd_probe_2026-12-18.json`。

| 求梯度的表达式 | 原生 | `flag_gems.enable()` |
|---|---|---|
| `x.square().mean()` | 梯度正常 | **未在图中使用**（断链） |
| `x.pow(2).mean()` | 梯度正常 | 梯度正常 |
| `(x * x).mean()` | 梯度正常 | 梯度正常 |
| `x.pow(2).sum()` | 梯度正常 | 梯度正常 |
| `x.mean()`、`x.sum()` | 梯度正常 | 梯度正常 |

失败信息是 `One of the differentiated Tensors appears to not have been used in the graph`。

消费者的 out、loss、dvalues、dRHS（与候选 SpMM 相同的 `index_add` 组合上套用 square loss）：

| 状态 | out | loss | dvalues | dRHS |
|---|---|---|---|---|
| 原生 | 与 CPU fp64 一致 | 0.016571667045 | `[0.013690, -0.021696668, 0.026386667, 0.026683334]` | 正常，与 CPU fp64 一致 |
| `flag_gems.enable()` | 有限 | 求梯度时报错 | 报错 | 报错 |

本栈原生 CSR matmul 不可用（`NotImplementedError: Could not run 'aten::addmm.out' with arguments from the 'SparseCsrnpu' backend`），所以纯 FlagGems 复现用 `index_add` 组合替代 CSR。候选包在交接包消费者上的对应记录摘在 `spmm-consumer-from-diagnostic-report.json`（来自 #91 诊断 wheel 的 48/49 报告）：

| 模式 | `_sparse_mm` | out | loss | dvalues | dRHS |
|---|---|---|---|---|---|
| only | 命中 6，失败 0 | 正常 | 0.000937329838 | `[0.001434591, -0.001240912, 0.00157145, 0.001173775]` | 正常 |
| all | 命中 6，失败 0 | 与 only 一致 | 0.000937329780 | 全 0 | 全 0 |
| context | 命中 6，失败 0 | 正常 | 0.000937329838 | 与 only 一致 | 正常 |
| spawn | 命中 6，失败 0 | 正常 | 0.000937329838 | 与 only 一致 | 正常 |

改 loss 或选择性启用只用于定位；正式验收保留原始 CSR、square loss 和默认全量启用。

**2026-12-22 补充，见 [`square-fix/README.md`](square-fix/README.md)。**

- 昇腾栈上的注册键：全量启用后 `aten::square` 的 `PrivateUse1` 是 FlagGems 的 kernel，`AutogradPrivateUse1` 是 torch_npu 为所有算子统一登记的后端回退（`VariableFallbackKernel.cpp:233`），`grad_fn` 变成 `CppFunction`。上游 v5.3.5 标签源码复现同样结果。
- 七组对照里，只把非原地 `square` 移出注册集、给隔离副本打补丁、上游标签打补丁这三种做法都让梯度恢复，对 `2x/N` 的误差 1.5e-8。打补丁的两个组保留 Triton 的 `x * x`，前向误差为 0；移出注册集会走 `pow(x, 2)`，前向误差 4.77e-7。
- 官方 wheel 下原始 CSR + `square().mean()` 小训练步：修复前 dvalues、dRHS 全零（0/4、0/12），修复后 4/4、12/12 非零，误差 9.67e-11、3.45e-10。
- `square_` 与 `square.out` 另有两处独立偏差，单列未修：全量启用下 `square_` 作用于非叶子时梯度静默出错（误差 0.92），作用于需要梯度的叶子时不报错并改写叶子；`square.out` 对需要梯度的输入由报错变成静默返回。
- 上游 FlagGems#12606 已列出 `square` 与 `square_`，修复方向见 FlagGems PR #12604。本补丁与它一致。

## 2. FlagFix 检索（固定 `59b50322f45fe917d1afe96c3b808078cfa26c03`）

在独立工具环境里安装，没有改动共享 site-packages：

```bash
git fetch --depth 1 origin 59b50322f45fe917d1afe96c3b808078cfa26c03 && git checkout --detach FETCH_HEAD
git submodule update --init --recursive
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -e .
FF=.venv/bin/flag-fixes
"$FF" --root . list                                   # 退出 0
"$FF" --root . show pow-square-ascend                 # 退出 0
"$FF" --root . show gelu-5867                         # 退出 0
"$FF" --root . show sdpa-efficient-attention-nan      # 退出 0
```

输出在 `flagfix/`：`list.txt`、三份 `show_*.txt`，以及对照本机文件后的 `applicability.json`。

目录共 23 个条目，只有 `reranker-last-token-logits` 是 `deployable: true`。没有针对 `aten::square` 反向断链、昇腾短序列 dQ NaN、embedding 结果键或 `check_env` 导入顺序的条目。

| 条目 | 目标 | 与本机 FlagGems 5.3.5 的关系 | 结论 |
|---|---|---|---|
| `gelu-5867` | `ops/gelu.py`、`fused/geglu.py`、`fused/gelu_and_mul.py`；ascend；未声明基线 | 三个文件的 SHA256 都等于条目的 after 快照 | 路径命中（本仓 gelu 的 Ascend 实现直接调 FlagGems 的 `ops/gelu.py`），但修复内容已包含，无需安装 |
| `pow-square-ascend` | `_ascend/ops/pow.py`；基线 `v5.3.5-3-gc107b31` | 哈希与 before、after 都不符 | 不适用。#93 的 gelu 用例不经过这个算子级包装层，故障签名（fp32 平方前向精度）也不吻合 |
| `sdpa-efficient-attention-nan` | `ops/attention.py` 前向；thead；基线 5.4.0 | 哈希不符 | 不适用。出问题的是 `flash_attention_backward.py` 的 `_flash_attn_bwd_dq_fused` |

`check`、`plan`、`apply`、`verify`、`rollback` 都没有执行：没有故障签名与基线同时吻合的条目，相关条目在该提交都是 `deployable: false`。

**阻塞项。** 本机 FlagGems 是镜像构建时从 `file:///<image-build-dir>/FlagGems` 安装的，该目录在本机不存在，所以没有“与设备实际加载版本一致、含 `src/flag_gems/` 的独立源码副本”可用。已回传版本（5.3.5）和这个阻塞，没有去改共享 site-packages。

为确认公开源码能否替代，把上游 `flagos-ai/FlagGems` 的 `v5.3.5` 标签（`a7620cc191a0b42e040194622c5758b22a7a25dc`）取到独立目录，逐文件比对 SHA256，记录在 `flagfix/source-copy-check.json`：

| 比对 | 数量 |
|---|---|
| 标签内文件 | 2609 |
| 与本机安装一致 | 2559 |
| 内容不同 | 40 |
| 本机缺失 | 10 |

上游标签不能当作匹配的源码副本。40 个不同的文件里包含与 #86 有关的几个：

- `ops/gelu.py`、`fused/geglu.py`、`fused/gelu_and_mul.py`：本机带 `wt-2026-09-10-fix`（#5867）本地补丁，与 FlagFix `gelu-5867` 的 after 快照一致。
- `_ascend/ops/pow.py`：本机带 `wt-2026-09-15-fix`（#5732 及后续）本地补丁，与 `pow-square-ascend` 的 before、after 都不同。
- `utils/libentry.py`：本机缺少标签里新增的“配置编译失败按非候选处理”的兜底，比标签旧。
- `ops/__init__.py`：本机缺少标签里的若干注册项。

`ops/flash_attention_backward.py` 与 `ops/attention.py` 和标签完全一致，短序列 dQ NaN 出的是未改动的上游代码。

## 3. `check-env` 对 Triton 的误报

`flagfix/` 旁边的 `triton-check-env/` 是四条命令的原样输出：

| 文件 | 结果 |
|---|---|
| `01_import_triton_first.txt` | 先 `import triton` 报 `Failed to load the backend extension: torch_npu` |
| `02_metadata_triton.txt` | `importlib.metadata.version("triton")` 报 `PackageNotFoundError` |
| `03_import_torch_npu_then_triton.txt` | 先 `import torch, torch_npu` 后：`3.5.1` |
| `04_triton_distributions.txt` | 没有名字含 triton 的发行包，只有裸包目录 |

所以 `check_env.py` 的回退探测把 Triton 报成未安装。实际版本 3.5.1，与环境锁一致。导入顺序问题交公共工具侧核查。

## 4. 不在本目录的内容

短序列反向 dQ NaN 的固定配置对照与 12-17、12-18 的观测时间线在 #91 的诊断包里：`probes/out/rc2_ascend910_efficient_attention_fix_diag_2026-12-17/`。

## 5. 短序列 dQ NaN 的独立跟踪（2026-12-22）

探针 `probes/ascend910_efficient_attention_bwd_short_seq_track.py`。每个格点是一个新的进程：固定种子 20261211 生成输入，不固定 autotune 配置，记录 `_flash_attn_bwd_dq_fused` 与 `_flash_attn_bwd_dkv` 实际选中的配置、dQ / dK / dV 的有限值数与 NaN 数、首个非有限值的坐标。只用 FlagGems 5.3.5 的函数，B=2、H=4、D=16、非 causal。矩阵是 S = 32 / 48 / 64 / 128 × fp16 / fp32，每格 5 个进程，共 40 个。

两轮，相隔约 28 分钟：

| 轮次 | 开始时间 | 异常进程 | 位置 |
|---|---|---|---|
| 第一轮 | 12:09:42 | **6 / 40** | 全部在 S = 32：fp16 2/5，fp32 4/5 |
| 第二轮 | 12:37:36 | **0 / 40** | 无 |

- S = 48、64、128 在两轮里都是 0/30。
- 第一轮里，异常与选中的 dq kernel 配置对应：S = 32 选 `(128, 64, w8, s3)` 的 3/3 异常，选 `(64, 128, …)` 的 2/2 异常，选 `(64, 64, w4, s3)` 的 1/1 异常；选 `(64, 32, w4, s2)` 的 3/3 与 `(32, 64, w4, s2)` 的 1/1 正常。
- 第二轮里，第一轮出过 NaN 的配置有两个被再次选中并通过：S = 32 fp16 的 `(64, 128, w4, s2)` 2 次正常，fp32 的 `(64, 128, w4, s3)` 1 次正常。fp32 出现最多的 `(128, 64, w8, s3)` 第二轮没有被选中。
- 异常形态六次都相同：dQ 4096 / 4096 全是 NaN，首个非有限值在 `(0, 0, 0, 0)`；dK、dV 全有限，前向正常。第一轮的探针只在三者全有限时才算误差，所以这六次没有 dK、dV 对 fp64 的误差值；第二轮补上了这项，但没有再出现异常。
- 全部有限的进程里，dQ、dK、dV 对 CPU fp64 的最大误差：fp32 不超过 8.9e-7，fp16 不超过 1.0e-3。

结合历史：12 月 17 日夜里未固定配置的 kernel 用例 10 次失败 9 次，固定配置下 S = 16 / 17 / 32 / 48 全部 NaN；18 日上午同一批固定配置有的出 NaN、有的正常，之后全部正常；22 日第一轮只在 S = 32 出，第二轮全部正常。

结论与之前一致：触发条件没有确定，不是“序列长度 + 配置”的确定函数，同一配置在不同时间结果不同。S = 32 出现的次数最多，S ≥ 48 在 22 日的 60 个进程里没有出现，但样本有限，不能当作边界。#93 的固定输入继续沿用，精度阈值不变。

输出：`probes/out/ascend910_efficient_attention_bwd_short_seq_track_2026-12-22.json`（第一轮）与 `..._run2_2026-12-22.json`（第二轮）。

## 6. 路径脱敏与扫描

复审指出归档里保留了执行机的绝对路径。已统一替换为占位符，除此之外内容未改：

| 占位符 | 含义 |
|---|---|
| `<workdir>` | 执行人的工作目录（FlagFix 的安装位置） |
| `<sys.prefix>` | 系统解释器的前缀，共享 site-packages 所在 |
| `<image-build-dir>` | 镜像构建机上安装 FlagGems 的目录 |
| `<home>` | 用户目录 |
| `<loaded-copy>`、`<upstream-src>`、`<upstream-fix-src>` | `square-fix/` 用到的三个隔离副本 |
| `<venv>`、`<wheel>` | `square-fix/` 的可丢弃 venv 与官方 wheel 的位置 |

`flagfix/list.txt` 与三份 `show_*.txt` 原是命令和输出的原样记录，替换后不再逐字节等于原输出。

替换后重新扫描本 PR 的全部文件：没有以 `<home>`、`/tmp`、`/workspace`、`/usr/local/python`、`/opt`、`/home` 开头的路径，没有 IPv4 地址、凭据或邮箱；出现的链接主机只有 github.com。`square-fix/` 的新产出从生成时就使用占位符。

`square-fix/README.md` 第 8 节记录了一次隔离失误：一次驱动运行把官方 wheel 临时装进了共享 site-packages，约两分钟后被同一驱动卸载，事后核对无残留。

## 7. 短序列反向 NaN 的继续跟踪：抓到一次触发窗口（2026-12-23 / 12-24）

按 12-23 复审第 4 项继续跟踪。先说新的结论：**12-24 09:52–09:53，跟踪第一次抓到了异常，而且恰好落在另一租户的作业把 0 号芯片显存从 3 GiB 抬到 37 GiB 的窗口里。** 异常形态也比 12-22 的“dQ 整片 NaN”多出两种：dK / dV 个别元素 NaN，以及 dQ 整个 (b, h) 块没被写到。

探针 `probes/ascend910_efficient_attention_bwd_dq_nan_track.py`。第一次调用与第 5 节同条件（公开函数、不固定 autotune 配置、不预填）。每个进程在第一次调用之后另做三件事，用来区分“算出了 NaN”和“输出没被写到”：

1. 同进程再调两次公开函数。第二次之前先释放缓存块，把一块释放的设备内存预填成哨兵值 1e4。
2. 把 `_flash_attn_bwd_dq_fused` 的 10 个候选配置各固定一次直接启动，dQ 与 D（delta）都先预填哨兵值，记录 NaN、inf、未写个数和对 CPU fp64 参考的误差。
3. 进程启动前记录设备状态：NPU 0 的功耗、温度、显存占用、各芯片 AICore 占用、主机负载。

### 轮次总表

| 轮次 | 时间 | 矩阵 | 进程数 | 异常 |
|---|---|---|---|---|
| run1 | 12-23 20:15–20:57 | S = 32 / 48 / 64 / 128 × fp16 / fp32，每格 10 | 80 | 0 |
| stress | 12-23 21:02–21:15 | S = 32 × 两 dtype，同芯片并发矩阵乘负载 | 20 | 0 |
| run2 | 12-24 09:46–10:28 | S = 32 / 48 × fp16 / fp32，每格 20 | 80 | 3 个进程（S = 32 fp16） |
| alloc-churn | 12-24 10:33–10:44 | S = 32 × 两 dtype，1 GiB 申请-写满-释放循环，带/不带负载成对 | 24（6 对 × 两 dtype） | 0 |
| ramp-hold | 12-24 10:48–10:59 | S = 32 × 两 dtype，128 MiB 申请-H2D-持有到 12 GiB，带/不带负载成对 | 24（6 对 × 两 dtype） | 0 |
| watch | 12-24 15:23–19:24 | S = 32 × 两 dtype 交替，值守 4 小时，种子持续递增，逐试记录显存与增量 | 428 | 0 |

### run2 的异常窗口

S = 32 fp16 的 20 个进程（09:46:12 起，每 ~31 秒一个）：

| 时间 | 种子 | 0 号芯片显存 | AICore | 结果 |
|---|---|---|---|---|
| 09:46:12–09:51:28 | 20261211–21 | 3272–3274 MB | 0% | 11 个进程全部正常 |
| 09:52:00 | 20261222 | **19431 MB** | 0% | call1：dK 4 个 NaN、dV 8 个；call3：dQ 4 个 NaN（首个在 (1, 3, 14, 14)）；直调 3 个配置各 512 个元素没写 |
| 09:52:32 | 20261223 | **37464 MB** | 0% | call2（预填后）：dK 2、dV 7 个 NaN；直调 4 个配置各 512 个元素没写 |
| 09:53:03 | 20261224 | **37465 MB** | 0% | call2：dK 5 个 NaN；直调 4 个配置各 512 个元素没写 |
| 09:53:34–09:55:41 | 20261225–29 | ~37809 MB | 28–35% | 5 个进程全部正常（另一作业在 0、1 两个芯片上稳定运行） |
| 09:56:12 起 | 20261230 与其余 60 个进程 | 37829 → 3273 MB（09:58 附近回落） | 0% | 全部正常 |

- **“没写”的形态**：512 个元素恰好是一个 (b, h) 块（32 × 16）。同一次直调里 D 没有未写位置；这些直调里 dq 与 dkv 的 NaN 都是 0，只有“没写”。没写块之外的其他元素对 fp64 参考的最大误差仍在正常范围（约 1e-3，fp16），所以不是“写错了值”，是“这些位置没有落写”。直调记录了未写个数但没记录未写块的位置，这是记录项的疏漏；三次窗口内进程之间“出问题的配置集合”也不同（run 12 是 `(64,32,4,2)`、`(64,128,4,2)`、`(64,128,4,3)`，run 13 与 14 相同，都是 `(32,64,4,2)`、`(64,64,4,3)`、`(64,64,8,3)`、`(128,64,8,3)`），不像某个配置的固定缺陷。
- **dK / dV 的 NaN**：2–8 个元素，出现在公开函数的调用里，坐标分散（如 dK (1, 3, 4, 0)、(1, 3, 8, 0)，dV (1, 3, 0, 6)、(1, 3, 5, 4)）。公开调用里输出缓冲来自 `torch.empty_like`，无法区分“算出 NaN”和“没写、旧内容恰是 NaN 位型”；直调的预填版没有出现 NaN，只有“没写”。
- **三次公开调用交错异常**：run 12 是 call1、call3 异常、call2（预填后）正常；run 13、14 只有 call2 异常、call1 与 call3 正常。异常不随“是否第一次调用 / 是否预填”稳定出现。
- **窗口对应关系**：异常的 3 个进程，正是设备快照采到 19431 与 37464 / 37465 MB 的那 3 个——另一租户的作业在约 90 秒内把显存从 3 GiB 抬到 37 GiB（约 380 MB/s 的新页分配），当时 AICore 还是 0%。作业进入稳定计算（28–35%）后 5 个进程正常；作业退出（09:58 前后显存回落到 3.3 GiB）后其余 60 个进程正常。

### 其他记录

- **首次调用选中的 dq 配置**：run1 的 8 个格点各有 6–8 种配置被选中，全部正常。fp32 在 S = 32 有 4 次选中 `(128, 64, w8, s3)`——12-22 第一轮里它 3 次全出 NaN，这次全正常。
- **固定配置直调**：run1 合计 800 次、stress 200 次、run2 800 次，异常只出现在 run2 的上述 3 个进程里。
- **预填哨兵**：所有正常进程里，dQ 和 D 中等于哨兵值的元素都是 0。
- **误差上限**（对 CPU fp64，全部有限时）：fp32 的 dQ / dK / dV 不超过 1.42e-6，fp16 不超过 1.4e-3。同一进程里三次公开调用的最大误差完全相同。
- **设备状态**：run1 期间功耗 159.7–162.1 W、温度 31–32 °C。`npu-smi` 的 `proc-mem` 在有进程运行时也报 “No process in device”，并发与否只能看 AICore / 显存采样和负载进程自己的计数。

**与 12-22 记录的关系。** 12-22 第一轮 6 次异常全部是“dQ 4096/4096 全 NaN，dK、dV 全有限”。按今天的形态，更合理的解释是整片输出都没被写到、而那块复用内存恰好是 NaN 位型：空缓冲的内容取决于此前谁用过这块显存。12-18 首轮“部分 NaN（1232 / 2048）”与“整块或大块”的描述也吻合“若干 (b, h) 块没写”。该解释仍需在可控复现的窗口里验证。

**alloc-churn 对照（未复现）。** 12-24 上午的另一租户作业已经退出，无法复用。为验证“并发内存分配压力”这个触发条件，负载进程按 1 GiB 申请 → 整块写一遍 → 计满 4 GiB 后全部释放并归还驱动的方式循环；每个种子先跑一个带负载的子进程，紧接着跑一个同种子、不带负载的子进程作对照。带负载子进程期间负载完成 3402–3790 轮（即每个子进程期间有 3.4–3.8 GiB 的新申请与整块写入，`npu-smi` 采到显存 4.4–8.0 GiB、AICore 0–14%）。24 个进程（带负载 12、对照 12）全部正常：这种“固定块 + 周期性整体释放”的分配方式没有复现异常。

**值守（跨租户组，没有等到正样本）。** 12-24 15:23–19:24 连续 4 小时，S = 32 的 fp16 / fp32 交替、种子持续递增，每试记录显存快照与相对上一次的增量。期间 0 号芯片显存始终在 3.09–3.42 GiB（最大增量 329 MB，17:41），没有出现上午那种跨租户爬坡窗口。428 个进程、4280 次固定配置直调全部正常；按显存状态分组：基线组 334 个、小幅波动组（滚动 ±2 试内增量 ≥ 100 MB）94 个，两组都是 0 异常。"跨租户显存变化"这一组因此没有正样本：异常目前仍只有 12-24 09:52–09:53 的一次自然观测，按管理方要求标记为环境相关风险项，不用"暂未复现"替代修复证据。探针与值守入口随本 PR 归档，可随时重跑；再次出现显存爬坡窗口时优先用同款值守复测。

**ramp-hold 对照（也未复现）。** 更接近租户爬坡的方式：128 MiB 申请 → pinned 内存 H2D 写入（模拟权重上传）→ 持有，计满 12 GiB 后整体释放并归还驱动、停 2 秒再爬。带负载子进程期间完成 104–116 块（约 13–15 GiB 新申请与 H2D 写入，速率 ~0.9 GB/s，与租户的 ~0.4 GB/s 同量级）。24 个进程（带负载 12、对照 12）全部正常。两种合成负载都没有复现异常；触发条件目前只在 12-24 09:52–09:53 的自然窗口里观察到过一次，合成复现未成功，不排除与租户作业当时的分配 / 传输模式或主机侧状态有关。

**编译缓存的旁证。** `_flash_attn_bwd_dq_fused.npubin` 的编译时间只有 12-10（125 个）、12-11（2 个）、12-17 22:21–23:33（43 个）和 12-23 10:36（2 个，来自诊断 wheel 安装检查的 verify）。12-18 到 12-22 之间没有新编译，12-22 两轮用的是此前编译好的同一批二进制：同一批二进制、同一配置、同一形状、同一种子，在两轮里结果不同。结合今天的窗口，触发条件在运行环境（并发显存压力）而不在“序列长度 + 配置”，也不在二进制差异。

**上游旁证。** FlagGems#12288（12-18 合入）在 NVIDIA H20 上弃用了 `_flash_attn_bwd_dkv` 的一个会产生错误 dK / dV 的候选配置。不是同一后端，也不涉及 dq kernel；它说明这组反向 kernel 的候选配置表里存在依赖硬件的数值问题，上游的处理是删掉出问题的配置。

**过程失误。** 12-23 19:55 的首次运行在第 23 个进程（S = 48、fp32、种子 20261211）返回后中断：父进程脚本对“子进程没有输出结果行”的情况缺少判空，抛了 TypeError。该子进程的退出码与 stderr 当时没有落盘，设备侧日志在这段时间没有错误行，原因无法查证；此前的 22 个进程全部正常。之后给子进程加了未捕获异常上报（stdout 上的 `PROBE_CRASH` 行），父进程改为落盘每个子进程的原始 stdout / stderr，再完整重跑。中断那次的 22 条记录不并入本节统计，原始文件也没有归档。另有一次参数写错的启动（12-24 09:41，本想跑 S = 32 / 48 各 20 个，实际排成了 S = 64 / 128 各 10 个），数分钟后终止并删除，未归档，随后重跑了 run2。

**文件**

- `probes/out/ascend910_efficient_attention_bwd_dq_nan_track_run1_2026-12-23.json`：run1，80 个进程。
- `probes/out/ascend910_efficient_attention_bwd_dq_nan_track_run2_2026-12-24.json`：run2，80 个进程，含异常窗口的逐进程设备状态与直调明细。
- `probes/out/ascend910_efficient_attention_bwd_dq_nan_stress_2026-12-23.json`：stress，20 个进程，附矩阵乘负载代码与计数。
- `probes/out/ascend910_efficient_attention_bwd_dq_nan_alloc_churn_2026-12-24.json`：alloc-churn 成对对照，附负载代码与计数。
- `probes/out/ascend910_efficient_attention_bwd_dq_nan_ramp_hold_2026-12-24.json`：ramp-hold 成对对照，附负载代码与计数。
- `probes/out/ascend910_efficient_attention_bwd_dq_nan_watch_2026-12-24.json`：值守 428 个进程，逐试显存快照与增量。
