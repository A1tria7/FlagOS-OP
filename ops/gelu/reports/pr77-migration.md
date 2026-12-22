# PR #77 → PR #68 GELU 迁移说明

## 目的

按照 PR #77 的评审结论，PR #68 是 P800 GELU 的唯一实现与合入主线。
本次只迁移 #77 中可复核且 #68 尚未完整保留的 forward 证据、边界 shape
和性能测试方法，避免形成两套 P800 实现。

## 来源与目标

- 来源：PR #77 `feat/aten-gelu-p800-sync`，最终提交
  `e1793c579ccaf12ab44b6bc8d16e6681fd7589b1`；
- 目标基线：PR #68 `feat/p800-dense-p0-64`，迁移起点
  `f24cc2a684990784f50c44a946e3a9643ece67d7`；
- 原始证据生成提交以报告、`ANALYSIS.md` 和 `manifest.json` 的逐项记录为准。

## 已迁移

- `reports/kunlunxin-p800.md`：#77 平台报告，增加历史证据边界声明；
- `evidence/kunlunxin-p800-2026-11-28/`：forward C1、黄金、三层、dispatch、
  72 项性能及运行时故障原始证据；
- `script/bench_perf.py`：增加 `pr77`/`merged` shape suite，并改为每个
  shape/dtype/mode/impl 使用独立子进程；
- `tests/unit/test_gelu_bench_isolation_cpu.py`：在 CPU 上固定迁移 shape、
  参数校验、子进程 case identity 和结果哨兵协议。

`pr77` suite 固定以下四组 shape：

| 名称 | shape |
|---|---|
| tail_hidden | `(1, 14336)` |
| small_activation | `(64, 1024)` |
| transformer | `(2, 64, 4096)` |
| throughput | `(2048, 2048)` |

以 3 dtype、2 mode、3 implementation 运行时共 72 项；任一子进程失败，
父进程记录错误并返回非零退出码。

## 明确未迁移

- #77 的 `kernel/kunlunxin.py`；
- #77 的 register、profile 路由和包入口；
- 将 #77 历史性能或精度结果表述为 #68 当前实现的验收结果。

因此 PR #68 现有 `kernel/p800_kunlunxin.py`、注册项和默认路由保持唯一、
保持不变。迁入的 raw log/JSON/manifest 未改写，仅在入口文档中标明来源和
适用边界。

## 复核命令

```bash
python3 -m pytest -q tests/unit/test_gelu_bench_isolation_cpu.py
python3 -m compileall -q ops/gelu/script/bench_perf.py \
  tests/unit/test_gelu_bench_isolation_cpu.py
git diff --check
```

P800 真机重新生成 #68 当前实现的 72 项证据：

```bash
python3 ops/gelu/script/bench_perf.py \
  --profile p800-kunlunxin --device cuda:0 --suite pr77 \
  --modes none,tanh --impls triton,flaggems,native \
  --json-out ops/gelu/reports/perf_gelu_p800-pr77-shapes.json
```

只有上述真机命令针对 #68 当前提交重新通过后，才能将新 JSON 作为 #68 的
当前性能证据；迁入的 #77 归档本身不满足这一条件。

## 迁移分支验证结果（2026-12-13）

- `tests/unit`：328 项通过，3 条既有 warning；
- 新增性能编排 CPU 契约：4/4 通过；
- `scripts/build_ops_index.py --check`：通过，`ops/README.md` 为最新；
- `python -m compileall`、`git diff --check`：通过；
- 历史 `bench_matrix.json`：确认 72 条记录，且
  `isolated_subprocess_per_case=true`；
- 敏感信息模式扫描：未发现明显密码、token 或私钥。

`scripts/evidence_check.py` 当前仍返回非零：4 条均来自本次未修改的
`sdpa_math`/`embedding` Ascend C2 派生证据源 SHA256 不匹配。本迁移没有
修改这些文件，也没有将该仓库级基线问题记为通过。

本次未针对 #68 当前 kernel 重跑 P800 72 项性能，因此没有生成或提交新的
`perf_gelu_p800-pr77-shapes.json`，也不更新当前实现的性能验收结论。
