# 性能用例注册表: 汇总样例与矩阵 kernel 层的 perf_cases()
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from common.perf import PerfCase

ROOT = Path(__file__).resolve().parents[1]

# (提供者 id, 文件路径)。模块需实现 perf_cases(profile) -> list[PerfCase]
PROVIDERS = [
    ("matrix.a1", ROOT / "tests/kernel_level/test_a1.py"),
    ("matrix.a2", ROOT / "tests/kernel_level/test_a2.py"),
    ("matrix.b", ROOT / "tests/kernel_level/test_b.py"),
    ("example.a2-op", ROOT / "examples/a2-op/example.py"),
    ("example.b-fullstack", ROOT / "examples/b-fullstack/example.py"),
    ("example.bmm-fullstack", ROOT / "examples/bmm-fullstack/example.py"),
    ("example.softmax-fullstack", ROOT / "examples/softmax-fullstack/example.py"),
    ("example.backward-example", ROOT / "examples/backward-example/example.py"),
    ("example.hw-kernel-example", ROOT / "examples/hw-kernel-example/example.py"),
    ("ops.sdpa", ROOT / "ops/sdpa/example.py"),
    ("ops.sdpa_math", ROOT / "ops/sdpa_math/example.py"),
    ("ops.embedding", ROOT / "ops/embedding/example.py"),
    ("ops.type_as", ROOT / "ops/type_as/example.py"),
    ("ops.clone", ROOT / "ops/clone/example.py"),
    ("ops.contiguous", ROOT / "ops/contiguous/example.py"),
    ("ops.copy_", ROOT / "ops/copy_/example.py"),
    ("ops._to_copy", ROOT / "ops/_to_copy/example.py"),
    ("ops.to", ROOT / "ops/to/example.py"),
    ("ops.dropout", ROOT / "ops/dropout/example.py"),
    ("ops.empty", ROOT / "ops/empty/example.py"),
    ("ops.empty_like", ROOT / "ops/empty_like/example.py"),
    ("ops.empty_strided", ROOT / "ops/empty_strided/example.py"),
    ("ops.detach", ROOT / "ops/detach/example.py"),
    ("ops.detach_", ROOT / "ops/detach_/example.py"),
    ("ops.item", ROOT / "ops/item/example.py"),
    ("ops._local_scalar_dense", ROOT / "ops/_local_scalar_dense/example.py"),
    ("ops.result_type", ROOT / "ops/result_type/example.py"),
    # wt-2026-11-09-sigmoid-p800
    ("ops.sigmoid", ROOT / "ops/sigmoid/example.py"),
    # P0 稠密组 + CSR SpMM（issues #55/#57/#66/#72/#74; example.py 的
    # perf_cases 按 profile 经 kernel.platform facade 选择交付实现）
    ("ops.linear", ROOT / "ops/linear/example.py"),
    ("ops.matmul", ROOT / "ops/matmul/example.py"),
    ("ops.layer_norm", ROOT / "ops/layer_norm/example.py"),
    ("ops.native_layer_norm", ROOT / "ops/native_layer_norm/example.py"),
    ("ops.softmax", ROOT / "ops/softmax/example.py"),
    ("ops._softmax", ROOT / "ops/_softmax/example.py"),
    ("ops.gelu", ROOT / "ops/gelu/example.py"),
    ("ops.tanh", ROOT / "ops/tanh/example.py"),
    ("ops.spmm", ROOT / "ops/spmm/example.py"),
    ("ops.efficient_attention", ROOT / "ops/efficient_attention/example.py"),
]

_cache: dict[str, object] = {}


def _load(provider_id: str, path: Path):
    if provider_id in _cache:
        return _cache[provider_id]
    name = "perf_provider_" + provider_id.replace(".", "_").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _cache[provider_id] = mod
    return mod


def available_providers() -> list[str]:
    return [pid for pid, _ in PROVIDERS]


def sys_path_entries() -> list[str]:
    return [str(p) for p in sys.path]


def sys_path_move_to_front(op_dir: Path) -> None:
    """把 op_dir 移到 sys.path[0]（存在则先移除再插入，避免重复堆积）。"""
    target = str(op_dir)
    sys.path[:] = [p for p in sys.path if str(p) != target]
    sys.path.insert(0, target)


def _purge_kernel_modules() -> None:
    """清掉裸名 kernel*/reference* 模块缓存（injection/a1_aten_ops 同款）。

    各算子 example 的 perf_cases 内部 ``from kernel import platform`` 按
    sys.path[0]（该 provider 的 OP_DIR）解析；不清缓存会让第二个及之后的
    算子拿到第一个算子的 kernel 包（本批 8 算子接入时实证）。
    """
    import sys

    for name in [m for m in list(sys.modules)
                 if m == "kernel" or m.startswith("kernel.")
                 or m == "reference" or m.startswith("reference.")]:
        del sys.modules[name]


def load_cases(profile, *, groups: list[str] | None = None,
               pattern: str | None = None) -> list[PerfCase]:
    """加载全部（或按 group / case_id 子串过滤）性能用例。

    单个提供者缺失 perf_cases 或导入失败时跳过并提示，不影响其余用例。
    每个 provider 构建 perf_cases 前清 kernel 模块缓存（跨算子隔离）。
    """
    cases: list[PerfCase] = []
    for pid, path in PROVIDERS:
        try:
            _purge_kernel_modules()
            # 缓存命中也要恢复该 provider 的导入路径：_load 命中 _cache 时
            # 模块顶层（含 sys.path.insert(OP_DIR)）不会再次执行，第二个
            # 算子起 `from kernel import platform` 会解析到更早插入的
            # OP_DIR（复审 #78 门禁轮问题 1：第二次 load_cases 时 linear
            # 取到 SpMM 的 backend）。
            op_dir = path.parent
            if str(op_dir) in sys_path_entries():
                sys_path_move_to_front(op_dir)
            else:
                sys.path.insert(0, str(op_dir))
            mod = _load(pid, path)
            fn = getattr(mod, "perf_cases", None)
            if fn is None:
                print(f"  [perf-registry] {pid}: 无 perf_cases，跳过")
                continue
            cases.extend(fn(profile))
        except Exception as e:
            print(f"  [perf-registry] {pid}: 加载失败跳过 ({e})")
    _purge_kernel_modules()
    if groups:
        cases = [c for c in cases if c.group in groups]
    if pattern:
        cases = [c for c in cases if pattern in c.case_id]
    return cases
