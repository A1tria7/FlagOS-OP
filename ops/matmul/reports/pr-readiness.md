# matmul：PR 自查与合并后回归

<!-- tyf-2026-10-23-fix; tyf <tyanfeng@mail.ustc.edu.cn> -->

## 2026-12-23 · #82 阶段提交

<!-- tyf-2026-12-23-fix -->

| 审阅 | 已交付 | 仍需复核 |
|---|---|---|
| [#82 注册和证据](https://github.com/FLAG-OP/FlagOS-OP/pull/82#issuecomment-7580281930) | `aad2b5b` 恢复双键和正确 VJP，见[真实 CPU dispatcher 矩阵](biren_evidence/pr82/validation.json)及下表 | 昇腾 NPU、P800 和 PPU 整合后硬件回归 |
| [#82 来源与回贴](https://github.com/FLAG-OP/FlagOS-OP/pull/82#issuecomment-7696532419) | [三条来源](../MERGE.md)，`1764604` 的 PPU、P800、Biren、MLU 注册和隔离回归 | 最终 SHA 的 CI 和维护者复审 |
| [#58 平台交付](https://github.com/FLAG-OP/FlagOS-OP/pull/58#issuecomment-7431375929) | [两路 144 组与三层](biren.md)，[48 项全量及定向复测](biren_evidence/pr82/perf.md) | 完整性能 1 WARN。[真实 C2](biren_evidence/pr82/c2.json) 有效命中 48 次，待复审 |
| [#58 接口](https://github.com/FLAG-OP/FlagOS-OP/pull/58#issuecomment-7431473202) | `platform`、`impl` 和旧 `backend="torch"` 路由及冲突检查，保留厂商版本识别 | `be8fffb` 三组引擎的布局适配与证据待复审 |

键顺序为 PrivateUse1、AutogradPrivateUse1。Windows CPU torch 2.8.0 下仅模拟设备可用性，
基键及公共默认入口从 00→10→00 修复到 00→11→00，Autograd 入口保持 00→11→00。
显式单键控制保留。各入口独立进程查询真实注册，销毁后恢复。未在 NPU 跑梯度。

| P800 哈希范围 | 与本阶段文件一致 | 差异和复核 |
|---|---|---|
| [#35 最终验证](https://github.com/FLAG-OP/FlagOS-OP/blob/5558fb6b5b64d8a7d508d28b3fe749b6243ff8d9/ops/matmul/reports/final_validation_p800-kunlunxin-gems5.json) | 4/9，含专属 kernel、输入规格、公共性能脚本 | 注册、shape、op_level、bench_perf 和 perf_common 变化。10 OK 沿用历史 |
| [#35 C2](e2e_vllm_c2_p800-kunlunxin-gems5.json) | 2/9，专属 kernel 与 triton_level | 注册、shape、模型准备、两个 runner 和两个注入文件均有差异 |
| [#82 复验](e2e_vllm_c2_p800-kunlunxin-gems5_pr82.json) | `12442ab` 为 15/16，`e4aabc5` 为 11/16，`be8fffb` 为 10/16，含 shape、P800 kernel 和两处公共注入 | register、Biren/MLU 后端、real_model、runner 和模型准备脚本变化（新增可选 head_dim，默认值不变），另有 op_level 变动。CPU 重放 2335/2336 两个 worker 各 12 次，未重跑 P800 |

从仓库根目录运行 `python3 ops/matmul/test/compatibility.py` 和
`python3 ops/matmul/example.py cpu`。具备对应设备时再执行以下命令，分别核对
三层、双输入梯度、CUDA 基键、Triton 启动及生成窗口命中。

```bash
python3 ops/matmul/example.py ascend910
python3 ops/test_packaging.py
python3 ops/matmul/example.py thead-ppu
python3 ops/matmul/example.py p800-kunlunxin-gems5
python3 ops/matmul/test/real_model.py --profile p800-kunlunxin-gems5 --tensor-parallel-size 2 --dtype bfloat16 --model "$MODEL" --out-dir "$OUT"
```

## 2026-12-23 · #82 寒武纪阶段（早于上述整合）

| 评审事项 | 结论 | 核对依据 |
|---|---|---|
| #35、#53、#58 来源与 `d93d6d6` | 已核对 | [迁入关系](../MERGE.md) 与 [候选实机派发](cambricon.md) |
| 算子精度与三层 | v02 C1 通过 | [三路各 216/216](accuracy.md)，候选设备守卫变化后的全量回执待核 |
| 候选键与执行路径 | 已验证 | 三模式后端和 Triton 均为 3/1/1 次，零回退，CPU 隔离和注销通过 |
| 独立性能 | 部分完成 | [同栈 143 OK、1 WARN，定向 2 OK](performance.md)。历史 backend 为 72 NEW |
| 真实 C2 | 待核 | Gemma3n 已真实生成，待取回三跑结果、同路径性能、离线复算和负例 |
| CPU 回归 | 阶段通过 | `cpu01` 容器内 CPU 示例、兼容测试通过，单测 509 通过、8 跳过。发生在后续 C2 脚本调整前 |
| 本地门禁 | 通过 | 3 个索引、包化导入 26/26、Markdown 链接和锚点、Python 语法、YAML、性能基线结构与 `git diff --check` |
| 证据检查 | LF 副本通过 | Windows 直接检查因既有 SDPA Math 和 Embedding 两个昇腾 summary 的 CRLF 出现哈希差异。仅在临时副本按 Git LF 验证，未改历史文件 |
| 独立待办 | 未解决 | [昇腾双键评审](https://github.com/FLAG-OP/FlagOS-OP/pull/82#issuecomment-7696532419)、PPU 回归、Biren 待办及其他平台真机复验 |

对照 [P800 复验证据](e2e_vllm_c2_p800-kunlunxin-gems5_pr82.json) 的 16 项
`source_sha256`，Git 基准匹配 15 项，已变化的是有离线复核记录的 `test/real_model.py`。
寒武纪阶段当时的工作区按 LF 匹配 13 项，另外两处差异为 `kernel/backends/mlu590.py` 与
`test/real_model_runner.py`。P800 专属实现和 `register.py` 未改动。原 24 次模型命中、
黄金及历史 10 OK 仅作原版本证据。修订 SHA、远端 CI 和维护者复审均待补。

## 2026-12-22 · #82 第一阶段 P800

| 检查 | 状态 | 范围 |
|---|---|---|
| #35 已认可证据 | 历史 | [最终验证 JSON](https://github.com/FLAG-OP/FlagOS-OP/blob/5558fb6b5b64d8a7d508d28b3fe749b6243ff8d9/ops/matmul/reports/final_validation_p800-kunlunxin-gems5.json)，沿用 Gems 5 的 10 OK，Gems 4.2 异常仅保留历史记录 |
| #82 版本 | 已核对 | `197ffa4` + 未提交修改。真机运行保留原 16 项 C2 和 Op 指纹，12 月 23 日测试脚本修订另见 `offline_audit` |
| P800 离线复核 | PASS | 新版审计重放原始 24 条调用，核实两张卡及 FlagGems 上下文内外两组日志，未重跑引擎 |
| CPU | PASS | 实际 PyTorch dispatcher 注册与注销、兼容入口和 C2 审计正反例 |
| 仓库单测 | 有条件通过 | 稀疏检出下 508 通过、8 跳过，1 项因 efficient_attention 缺少已排除的黄金文件失败。隔离副本仅补回 HEAD 的首份样本后 509 通过、8 跳过 |
| P800 真机 | PASS | 三层、三种注册策略、FlagGems 共存、五种黄金入口各 216/216 |
| P800 C2 | 实测通过，待复审 | [本轮记录](e2e_vllm_c2_p800-kunlunxin-gems5_pr82.json)，两名 worker 生成期共 24 次，3/3 token 序列一致 |
| 整体合并 | PENDING | 本轮没有新提交或远端 CI 结果。昇腾双键、PPU 回归、寒武纪与壁仞独立验收另行处理 |

环境、版本差异及命令见 [P800 专项报告](p800-kunlunxin.md)。

## 2026-12-09 · #35 主线整合复验（以下为当时记录）

| 项目 | 结果 |
|---|---|
| 主线基准 | 官方 main `dd4aece`，基于集成分支 `1fad187` |
| P800 精度、三层与分发 | `p800-kunlunxin-gems5` 的 216 组黄金、三层、三种执行模式已实测 |
| 仓库检查 | CPU 单测、包化导入扫描、算子索引、环境索引与 evidence check 已复核 |
| PPU 回归 | 整合后的兼容路径和 CPU 分形态/反向回归通过。整合后的 PPU 三层和基键真机回归待平头哥侧验证 |
| P800 真实引擎 | TP=2 原生/注入验证完成，模型前向命中 24 次，C2 待维护者审阅 |
| P800 当前性能门禁 | Gems 5 中央基线 10 条，独立复验 10 OK / 0 WARN / 0 FAIL |
| 历史性能异常 | Gems 4.2 原判定 4 FAIL / 4 WARN。八项在 Gems 5 同栈全量及定向复测中落入 OK。旧环境异常的逐项根因与修复待确认。Gems 5 全量复测另有一项 Native 反向波动待跟踪 |
| 原生边界 | 207/216 黄金通过，空批维在 XMLIR BMM 报错 |
| 合并协调 | 公共复用范围及三个 PR 的承接顺序见 [MERGE.md](../MERGE.md)。待维护者确认承接安排 |

Matmul 专项 CPU 回归由 `python3 ops/matmul/example.py cpu` 运行。
性能复验使用主线的门禁脚本和独立的 Gems 5 基线。
[CPU 回归范围](test-report.md) · [性能复现](performance.md)

## 2026-10-23 · 原 PR 的历史记录

日期：2026-10-23。开发者：陶焱烽；Git 作者身份：
`A1tria7 <a1tria1003@gmail.com>`。

状态：**PARTIAL**。本阶段目标是 A1 功能、正确性、C1 最小消费者和初始
性能记录。性能门禁仍保留 `4 FAIL / 4 WARN`，不声明完整交付验收通过。
本次不扩展 C2 真实引擎、不升级到 FlagGems 5.0，也不调整性能基线。

## 自查范围

| 项目 | 状态 | 证据 / 范围 |
|---|---|---|
| 核心八件 | PASS | README、REPORT、包入口、reference、register、example、kernel、test 齐全 |
| 算子目录 | PASS | 已登记 `ops/catalog.yaml`，生成 `ops/README.md`，目录一致性检查通过 |
| 包化导入 | PASS | 按 CI 扫描全部 17 个算子；屏蔽 Triton、FlagGems、torch_npu、torch_mlu 后仍全部通过 |
| 包模式 / 脚本模式回归 | PASS | 两种入口的 torch backend 广播前向、双输入梯度及缺少 Triton 的错误信息通过 |
| 仓库单元测试 | PASS | `tests/unit`：49 passed；本机临时环境，仅 CPU 检查 |
| 环境 / 镜像索引 | PASS | `build_env_index.py --check`、`build_base_image_index.py --check` |
| 文档 / 语法 / 配置 / 基线结构 | PASS | 按 CI 脚本检查提交文件与本次新增文件快照，均 0 错误 |
| intake 契约 | PASS | `intake_validate.py --validate-only`：2 case，0 错误 |
| 目标设备功能回归 | PASS | XPU 2：黄金直调/A1 各 144/144；三级及 FlagGems 共存通过 |
| 性能对照 | PASS | native/Triton 前后向及三 dtype 记录、报告、144 条基线齐全 |
| 性能门禁 | PARTIAL | 历史完整复测 136 OK / 4 WARN / 4 FAIL；自研 72 条全部 OK |
| 多平台文档 | 不适用 | 当前只登记昆仑芯实测；其他平台正式适配时补 PLATFORM / MERGE |
| 署名 | 已标注，提交时复核 | 改动标记格式 `tyf-2026-10-23-fix` 与本人邮箱；Git 作者保持 `A1tria7` |

`ops/test_packaging.py` 完整脚本依赖 Ascend NPU，并包含固定路径；本次
包化 PASS 指 `.github/workflows/ci.yml` 的 CPU 导入扫描，不声称跑过 NPU
双算子消费段。仓库单元测试通过也不能替代 P800 的设备实测。

## 本次改动

1. `register.py` 在选择 backend 时才加载具体实现。查看 `register_a1`
   导出不再要求安装 Triton；每次注册的前后向函数绑定在该注册闭包中。
   显式区分包与脚本路径，保留真实缺失依赖异常。
2. 登记 matmul 的 P800 范围，明确 `PARTIAL` 和未闭合的性能门禁。
3. 补齐 C1 消费者字段和历史源码身份，按新规范区分历史证据与本次回归。

## P800 回归范围与身份

| 字段 | 值 |
|---|---|
| consumer_type | `MatmulConsumer`：两次 matmul + FlagGems GELU，含双输入及权重反向 |
| 证据等级 | C1 最小消费者 |
| 引擎 / 版本 | PyTorch eager 2.9.0+cu129；FlagGems 4.2.1rc0 |
| 编译器 | Triton 3.0.0+03c4c9be，`XMLIR_MATMUL_FAST_MODE=0` |
| profile | `p800-kunlunxin`，物理 XPU 2，`CUDA_VISIBLE_DEVICES=1,2` → `cuda:1` |
| 测试日期 | 2026-10-23 |
| 基础 commit | `ab601cf` 加本次未提交改动；不是纯净 commit 的测试结果 |
| 运行隔离 | 个人容器、UID 1030、独立源码目录和 Triton 缓存；逐测试进程执行 |

环境核对采用个人容器 root 身份，只读检查全部版本与锁一致。普通 UID 查询
部分厂商包元数据返回空值，历史试验使用过带空值处理的环境检查脚本。
当前复用主线检查脚本。功能测试使用普通 UID，验证实际运行能力。

下表记录 2026-10-23 的源码指纹，路径相对于 `ops/matmul/`。

| 文件 | SHA256 |
|---|---|
| `register.py` | `848ed851f06e4b1de82ecd2c9c6d4f7f86f999063e3b7caf7e9fd32ffee06e07` |
| `kernel/triton_level.py` | `fe160e9251b71bafda052098427dbe4398679badc1e86e1d173adad40a5d6228` |
| `test/framework_level.py` | `e7cff6e41979849638f45e1a2f2882deb1e823a54e827a53a2f4a0e46b6f4881` |

| 本次执行 | 结果 |
|---|---|
| CPU 黄金重建 | 144 组前向和双输入梯度 |
| kernel | 144 组；哨兵及零 stride 反向 PASS |
| K=1/2 SRAM 残留 | 36/36 PASS |
| Triton 黄金 | 144 pass / 0 fail，最坏相对误差 `7.75e-3` |
| A1 黄金 | 144 pass / 0 fail，144 次命中，最坏相对误差 `7.75e-3` |
| A1 op | 15 次命中，最坏原生相对误差 `1.087e-2` |
| C1 framework | 2 次命中；输出及三个梯度误差 `[0.001719, 0.003446, 0.003509, 0.002811]` |
| 一键三级 | kernel / op / framework 全部 PASS |
| FlagGems 共存 | 排除其既有 `copy_` 问题后 15 次命中，最坏相对误差 `1.087e-2` |

全部测试为独立进程、退出码 0。C1 功能结果可以标记 PASS；性能没有在本轮
重新采集，仍采用历史门禁结论。历史试验的环境脚本在普通 UID 下返回退出码 1，
报告 XMLIR 元数据不可读。

## 复现入口

CPU 环境需 PyTorch、PyYAML、pytest；目标设备使用锁定的厂商运行时。

```bash
python3 scripts/build_ops_index.py --check
python3 -m pytest tests/unit -q
python3 scripts/check_env.py --device p800-kunlunxin
python3 ops/matmul/script/gen_golden.py
CUDA_VISIBLE_DEVICES=1,2 XMLIR_MATMUL_FAST_MODE=0 python3 ops/matmul/example.py p800-kunlunxin
CUDA_VISIBLE_DEVICES=1,2 XMLIR_MATMUL_FAST_MODE=0 python3 ops/matmul/script/check_accuracy.py --impl triton --device p800-kunlunxin
CUDA_VISIBLE_DEVICES=1,2 XMLIR_MATMUL_FAST_MODE=0 python3 ops/matmul/script/check_accuracy.py --impl a1-triton --device p800-kunlunxin
CUDA_VISIBLE_DEVICES=1,2 XMLIR_MATMUL_FAST_MODE=0 python3 ops/matmul/test/op_level.py p800-kunlunxin --with-flaggems
```

运行设备测试前确认目标卡空闲，并为本轮设置独立 `TRITON_CACHE_DIR`。
性能遗留保持 [性能报告](performance.md) 的原始结论，待后续性能阶段处理。
