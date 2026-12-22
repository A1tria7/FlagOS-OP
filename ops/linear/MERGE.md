# 多平台合并流程（MERGE）— linear

> 新平台实现合入本目录的固定流程。范式实证: thead-ppu（issue #55 首平台）
> → ascend910（issue #72, 2026-12-08）→ p800-kunlunxin（issue #64, PR #68）。
> 核心原则: **黄金/测试/注册链复用, 只写 kernel 本体**
> （`kernel/platform.py` 中性 facade 路由）。

## 七步流程（ascend910 实际执行记录）

1. **黄金复用**: `goldendata/` 平台无关（CPU 生成），新平台直接跑
   `script/check_accuracy.py --impl native --device npu:0`——不过黄金不谈
   合并（Ascend 24/146/150 例按算子全过，见 reports/accuracy.md）
2. **kernel 本体**: `kernel/ascend910.py`——`PLATFORM` / `SUPPORTED_DTYPES`
   / 中性函数 / `_DEVICE_PROBE` 四件套（native 委托（ATen addmm/mm 组合）；实现在
   `common/ascend_dense.py` 复用，绑定守卫在算子目录）
3. **facade**: `kernel/platform.py`——`PLATFORM_MODULES` 加
   `"ascend910": "ascend910"` + `backend_fn` 中性名解析
   （thead 保留 `*_ppu` 历史命名）
4. **register 选择器**: `register.py` 的 `_BACKENDS` 加 ascend910;
   `_backend_for` 识别 `AutogradPrivateUse1` / `PrivateUse1` →
   ascend; Ascend 注册 **双键**（AutogradPrivateUse1 + PrivateUse1; grad/no_grad 走 Autograd 键,
   inference_mode 走基键）；thead 保持 AutogradCUDA
5. **_profile 探测链**: `_profile.py` 加 ascend910 分支（默认 `npu:0`，
   `<OP>_TEST_DEVICE` 可覆盖; 自动探测链 mlu → xmlir → PPU → npu → cpu）
6. **三层验证**: `python3 test/kernel_level.py ascend910` /
   `test/op_level.py` / `test/framework_level.py` 全绿；
   `script/check_accuracy.py --device npu:0` 过黄金；
   `script/bench_perf.py --device npu:0 --json-out
   reports/perf_linear_ascend910.json`；真实引擎 C2 见
   `probes/ascend910_dense_c2.py`
7. **文档同步**: README / REPORT 平台列、reports/ 增量、本文件与
   PLATFORM.md 平台分节、catalog.yaml（逐 profile 证据记录）、
   env lock、CHANGELOG

## 七步流程（p800-kunlunxin 实际执行记录）

1. **黄金复用**: `goldendata/` 平台无关（CPU 生成）, 新平台跑
   `script/check_accuracy.py --profile p800-kunlunxin`——不过黄金不谈合并
2. **kernel 本体**: `kernel/p800_kunlunxin.py`（native 委托, 后端键 CUDA
   redispatch; 前置取证见 probes/p800_dense_sparse_report.md）
3. **facade**: `kernel/platform.py`——`PLATFORM_MODULES` 映射 + 中性 API
   （thead_ppu 加中性别名, 行为不变）
4. **register 选择器**: `_BACKENDS` 加一行 + AutogradCUDA/CUDA 双候选按
   **栈身份**路由（torch_xmlir 可导入 → p800; 设备名含 PPU → thead;
   进程级缓存）
5. **_profile 探测链**: `_profile.py` 加 p800 分支（默认 `cuda:1`, 环境变量
   可覆盖; 自动探测链 mlu → xmlir → PPU → npu → cpu）
6. **三层验证**: `python3 example.py p800-kunlunxin` 一键 +
   `script/check_accuracy.py --impl native --profile p800-kunlunxin`
7. **文档同步**: README / REPORT 平台列、reports/ 增量、本文件与
   PLATFORM.md p800 节、catalog.yaml、env lock

## 验证矩阵终态（三平台）

| 层 | 命令 | 结果 |
|---|---|---|
| 三层（thead-ppu） | `python3 example.py thead-ppu` | PR for #55 已交付（ppu 侧记录） |
| 三层（p800-kunlunxin） | `python3 example.py p800-kunlunxin` | ✅ 三层全绿（2026-11-30, 物理 XPU2） |
| 黄金（p800） | `script/check_accuracy.py --impl native --profile p800-kunlunxin` | ✅ 见 reports/accuracy.md |
| 包化共存 | `python3 ops/test_packaging.py` | 见 reports/test-report.md（容器 torch_npu 缺项为在册环境限制） |
| kernel（thead-ppu） | `python3 test/kernel_level.py thead-ppu` | issue #55 已交付 |
| kernel（ascend910） | `python3 test/kernel_level.py ascend910` | ✅（见 reports/test-report.md） |
| op（ascend910） | `python3 test/op_level.py ascend910` | ✅ 双键拦截; inference_mode 命中 1 |
| framework（ascend910） | `python3 test/framework_level.py ascend910` | ✅ mini consumer 容差对拍 |
| 黄金（ascend910） | `script/check_accuracy.py --device npu:0` | ✅（见 reports/accuracy.md） |
| CPU 路由（mlu590 / biren） | `python -m pytest tests/unit/test_linear_mlu_biren_cpu.py` | ✅ 公共形状、反向公式、双键注册通过 |
| 三层（biren 真机） | `python3 example.py biren` | ✅ kernel/op/framework 全绿（2026-12-22） |
| 三层（mlu590 兼容性真机） | `python3 example.py mlu590` | ✅ kernel/op/framework 全绿（2026-12-22） |
| 黄金（mlu590 兼容性真机） | `script/check_accuracy.py --profile mlu590 --impl native` | ✅ 146/146，worst_rel `7.812e-3` |
| 黄金（biren 真机） | `script/check_accuracy.py --profile biren --impl native` | ✅ 97/97，worst_rel `8.403e-3` |

## 合并冲突解决范式

- 文档冲突: 双方内容**并列**（PLATFORM.md 按平台分节）, 不删任何一方
- 代码冲突: 统一采 **platform facade** 新范式（`kernel/platform.py` 中性
  API; 旧裸 `from kernel.thead_ppu import` 全部迁移）
- rebase 后必须: 本机全链回归 + `ops/test_packaging.py`（多算子同进程）
  + `scripts/build_ops_index.py --check` 双绿才可合并
