# 合并流程（MERGE）— ops/matmul 公共骨架

> 本目录为公共算子骨架，thead-ppu 首交付（issue #55）。昆仑芯 #35、
> 寒武纪 #53 和壁仞 #58 按各自平台的实测证据验收。

## 公共模块复用清单

| 模块 | 可复用内容 | 各平台接入点 |
|---|---|---|
| `kernel/_shape.py`、`reference.py` | `matrix_inputs`、`restore_output`、`matmul_backward` 统一向量升降维、批维广播及梯度归约。CPU FP32 reference 用于对拍。 | 将本平台的 GEMM 传给 `matmul_backward`，并单独验证设备上的布局、dtype 和边界。 |
| `kernel/backends/__init__.py`、`register.py`、`__init__.py` | 延迟加载、显式 profile 选择、`register_a1`、`counter["n"]` 以及旧调用兼容。 | 扩展后端表、设备守卫和 `_implementation`。按设备注册键绑定自身的前后向及回退，保留原有 PPU 入口。 |
| `goldendata/`、`script/gen_golden.py`、`script/check_accuracy.py`、`example.py`、`test/` | 输入规格、固定种子、CPU 黄金判卷、分层验证入口及包态/脚本模式的 CPU 回归。 | 在对应 profile 增加专项形态、执行模式和消费链路验证。 |
| `script/bench_perf.py`、`script/perf_common.py` | 同一组输入的横向配对、case ID 命名和 `perf_cases(profile)` 接口。 | 选择各自的算法入口、设备计时与工作负载，按 profile 保存基线、性能报告和 C2 证据。 |

P800 Triton GEMM、XMLIR 守卫、动态 K 和矩阵轴零 stride 处理留在
`kernel/backends/p800_kunlunxin.py`。P800 的 CUDA / AutogradCUDA 注册策略
和 FlagGems 对照结果按该平台记录。

## #82 第一阶段 · P800

在 `197ffa4` 上保留现有统一后端和公共形状逻辑。按
[#82 复审](https://github.com/FLAG-OP/FlagOS-OP/pull/82#issuecomment-7696532419)
仅补齐 P800 逐键断言、生成期路由审计及版本追踪。注册与审计复用
`register.inference_key_for_backend`，不移入旧分支的私有注入。
[#35 最终验证 JSON](https://github.com/FLAG-OP/FlagOS-OP/blob/5558fb6b5b64d8a7d508d28b3fe749b6243ff8d9/ops/matmul/reports/final_validation_p800-kunlunxin-gems5.json)
用于历史对照。源码差异与新实测见 [P800 专项报告](reports/p800-kunlunxin.md)。

## #82 统一承接表 · 2026-12-23

不整支合入历史 PR。上游基准 `79f1af2` 保留平头哥、#78 及公共厂商版本识别。
`aad2b5b` 恢复昇腾从任一入口注册双键。显式单键、推理直调和训练反向分别验证。

| 来源 | 已迁入 | 沿用证据 | 本轮修订及待复验 |
|---|---|---|---|
| #35 `4df994d`、`5558fb6` | 形状规则、解析反向、P800 Triton | 原 216 组黄金、10 OK，#82 历史 24 次引擎命中 | CPU 选键和离线重放通过。当前公共代码需 P800 重跑 |
| #53 `3307324`、`d93d6d6` | MLU590 Triton 和 PrivateUse1 推理 | 旧 144 组，[v02 三路 216 组](reports/cambricon.md) | `d3c8045` 设备上下文、性能与独立引擎工具。候选全量回执与 C2 待核 |
| #58 `c6c17ea`、`4e7a2bf` | SUPA 原生组合、布局处理、7 形状 smoke、设备与性能入口 | [历史 96/96](reports/biren_evidence/biren_evidence/)、11 月 48 条基线 | `1764604` 兼容 torch、优化单矩阵，直调及 A1 各 144/144，完整性能 47 OK、1 WARN。`be8fffb` [单卡真实 C2](reports/biren.md) 取得 48 次有效命中，待复审 |

`d93d6d6` 归属 #53。各平台的证据边界和复验命令见[自查表](reports/pr-readiness.md)。

## #35、#53、#58 原承接顺序与验收职责

目前 #53 的 `3307324` 和 #58 的 `4e7a2bf` 均继承 #35 的旧提交
`4df994d`，#58 还包含 #53 与后续 MLU 修正 `d93d6d6`。

1. **#35 昆仑芯**先在官方 `main` 的 Matmul 目录上提交公共整合和 P800
   后端。P800 方负责 Gems 5 的三层与黄金、三种执行模式分发、真实引擎
   C2、性能和历史异常取证。PPU 方负责核验公共整合后的 PPU 原生委托、
   三层与基键路径。
2. **#53 寒武纪**以维护者确认的公共整合提交为基底，承接 MLU590 后端、
   设备守卫及 `AutogradPrivateUse1` 绑定。寒武纪方核对 MLU 修正归属，
   在自己的 profile 验证支持范围、三层和对应证据。
3. **#58 壁仞**以同一公共基底及已确认的 MLU 承接关系整理壁仞增量。
   核对已经由 #53 承接的提交和 `d93d6d6` 的归属，再提交壁仞适配。
   壁仞方验证支持的 dtype、设备守卫、分发、消费与性能边界。

公共提交与下游承接顺序待维护者确认。平台证据按 `ops/catalog.yaml`
的 profile 单独登记。[P800 #35](https://github.com/FLAG-OP/FlagOS-OP/pull/35) ·
[寒武纪 #53](https://github.com/FLAG-OP/FlagOS-OP/pull/53) ·
[壁仞 #58](https://github.com/FLAG-OP/FlagOS-OP/pull/58)

## 合并检查

1. **基线对齐**: 基于 main 最新 `ops/matmul`（本骨架）重建 PR 分支。
2. **平台文件合并**: `kernel/` 下按 sdpa 范式启用 `kernel/backends/`
   选择器（第二平台出现时）; 各平台 backend 保留自己的守卫与绑定文档。
3. **register 合并**: `_backend_for` 扩表 + `_probe_ok` 各平台守卫
   （xmlir → p800、torch_mlu → mlu590、PPU 栈 → thead）; key 映射按
   各自 PLATFORM.md（P800=AutogradCUDA + 推理 CUDA、
   MLU=AutogradPrivateUse1、PPU=AutogradCUDA）。
4. **catalog 合并**: `ops/catalog.yaml` 的 platforms 按 family 合并,
   逐 profile 证据记录不共享（issue #41 口径）; 跑
   `python3 scripts/build_ops_index.py --check`。
5. **perf 注册合并**: `common/perf_registry.py` 的 provider 名不冲突
   （ops.matmul.<impl> 命名空间）; 形状组按平台分档。
6. **测试合并**: 三层测试的平台分段用 `platform=` 显式守卫;
   `--all` 同进程串跑不残留（钉选/env 恢复惯例）。
7. **回归验收**: 各平台 `python3 example.py <profile>` 三层全绿 +
   `build_ops_index --check` + `evidence_check` + `pytest tests/unit`。


## Ascend 910 合入记录（issue #72, 2026-12-08）

- 本平台按 **platform facade 范式**合入: `kernel/ascend910.py` +
  `kernel/platform.py`; `_BACKENDS` 扩 ascend910; 双键
  `AutogradPrivateUse1 + PrivateUse1`（grad/no_grad + inference_mode）。
- 实现: 分形态 dot/mv/mm/bmm 组合复用厂商 GEMM; 2D/3D/广播/1D 全形态
  与 `aten::matmul` 原生逐位一致（probe items.matmul_route）。
- 三层/黄金/性能全绿; C2 为 routing-boundary（引擎内定向探针逐位一致）。
- 回归: `python3 test/kernel_level.py ascend910` +
  `test/op_level.py` + `test/framework_level.py` +
  `scripts/build_ops_index.py --check` + `pytest tests/unit`。
