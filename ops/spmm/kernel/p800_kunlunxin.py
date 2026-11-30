"""P800 (Kunlunxin XMLIR) spmm backend — index_add 分块组合（自建, 原生不可用）。

台账结论（issue #66; probes/p800_dense_sparse_probe.py 真机取证, 物理 XPU2,
2026-11-29; 原始 JSON 的 ``sparse_mm_native`` / ``sparse_upstream_triton`` 项）:

- **原生 CSR SpMM 在本栈完全不可用**: ``torch.sparse.mm`` /
  ``aten::_sparse_mm`` 对 fp16/bf16/fp32、int32/int64 索引一律
  ``RuntimeError: CUDA error: initialization error when calling
  cusparseCreate(handle)``（冷/暖皆然）; COO 同错; CSC ``invalid device
  function``; BSR(4×4) 可用但 BSR(1×1)（与 CSR 等价的布局）触发 ATen 内部
  断言; 梯度全部失败。``_sparse_mm_reduce_impl`` 的 CUDA 键是 XMLIR
  ``ts_eager_fallback``。 FlagSparse 未安装, xtorch_ops 无 CSR SpMM 原语。
- **上游 FlagGems 的 Triton CSR kernel**（519ea4f3, 安装版 5.0.0 没有）在
  P800 上可编译、结果正确, 但比 index_add 组合慢约 3 倍（4096²/nnz 33.6 万:
  32.7 ms vs 10.8 ms; 65536²/nnz 215 万: 208 ms vs 67 ms）, 且在
  (1024, 64, 512) fp16 上**把进程硬退出**（无 Python 异常）——不可作生产。
- 结论按 issue #66「原生不可用 → 自建」分支: 生产路径 = index_add 组合
  （台账记载的原训练回退路径）。

与 thead-ppu 后端（issue #57, 同一公共 reference/测试）的差异:

- **fp32 累加分块**: 组合的临时张量是 ``nnz×N`` 的 fp32（gather 的
  ``dense[col]`` 与逐元素乘积）。Gowalla 规模（nnz 千万级 × N=64）下达 GB 量级,
  因此按元素数分块（默认每块 ≤ 64M 个 fp32 元素 ≈ 256 MiB, 环境变量
  ``SPMM_P800_CHUNK_ELEMS`` 可覆盖, 0 = 不分块即 thead-ppu 行为）。
  分块只改变累加分组, ``index_add_`` 本身就是原子累加, 结果等价。
"""
from __future__ import annotations

import importlib.util
import os

import torch

PLATFORM = "p800-kunlunxin"
SUPPORTED_DEVICE_TYPES = ("cuda",)  # XMLIR 将 XPU 呈现为 CUDA 张量
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_HAS_KUNLUNXIN_STACK = None

# fp32 累加临时张量的元素数上限（每块）; 0 = 不分块。
CHUNK_ELEMS = int(os.environ.get("SPMM_P800_CHUNK_ELEMS", str(1 << 26)))


def _has_kunlunxin_stack() -> bool:
    """进程级 XMLIR 栈识别（与 ops/embedding/kernel/p800_kunlunxin.py 同款）。"""
    global _HAS_KUNLUNXIN_STACK
    if _HAS_KUNLUNXIN_STACK is None:
        if importlib.util.find_spec("torch_xmlir") is None:
            _HAS_KUNLUNXIN_STACK = False
        else:
            try:
                import torch_xmlir  # noqa: F401

                _HAS_KUNLUNXIN_STACK = True
            except Exception:
                _HAS_KUNLUNXIN_STACK = False
    return _HAS_KUNLUNXIN_STACK


def _device_is_p800(device: torch.device) -> bool:
    if device.type not in SUPPORTED_DEVICE_TYPES:
        return False
    return _has_kunlunxin_stack()


def _validate(csr: torch.Tensor, dense: torch.Tensor) -> None:
    if not _has_kunlunxin_stack():
        raise RuntimeError(
            f"spmm 是 PLATFORM={PLATFORM!r} 绑定实现，当前环境无 XMLIR 栈"
            "（见 ops/spmm/PLATFORM.md）")
    if not csr.is_sparse_csr:
        raise TypeError("spmm expects a CSR sparse tensor as self")
    for name, t in [("csr", csr), ("dense", dense)]:
        if t.device.type not in SUPPORTED_DEVICE_TYPES or not _device_is_p800(t.device):
            raise RuntimeError(
                f"spmm 是 PLATFORM={PLATFORM!r} 绑定实现，"
                f"{name} 在 {t.device!r}（非 XMLIR 栈）")
    if csr.dtype not in SUPPORTED_DTYPES:
        raise RuntimeError(
            f"spmm p800 backend 不支持 csr.dtype={csr.dtype}；"
            f"支持: {[str(d) for d in SUPPORTED_DTYPES]}")
    if dense.dtype not in SUPPORTED_DTYPES:
        raise RuntimeError(
            f"spmm p800 backend 不支持 dense.dtype={dense.dtype}；"
            f"支持: {[str(d) for d in SUPPORTED_DTYPES]}")
    # 交叉 dtype 校验（评审 2026-11-30 第 2 点: 此前此处比较 csr.values()
    # 与 csr 自身 dtype——同义反复, 混 dtype 静默放行; 注册层同语义）
    if csr.dtype != dense.dtype:
        raise ValueError(
            f"spmm expects csr and dense to have the same dtype, got "
            f"{csr.dtype} and {dense.dtype}")
    if dense.layout != torch.strided:
        raise RuntimeError(
            "spmm p800 backend requires a strided dense tensor")
    if crow_indices_dtype(csr) not in (torch.int32, torch.int64):
        raise RuntimeError(
            f"spmm p800 backend 不支持 CSR 索引 dtype={crow_indices_dtype(csr)}")
    if csr.device != dense.device:
        raise RuntimeError(
            f"spmm device mismatch: csr={csr.device}, dense={dense.device}")
    if csr.shape[1] != dense.shape[0]:
        raise ValueError(
            f"spmm shape mismatch: csr ({csr.shape[0]},{csr.shape[1]}) @ "
            f"dense ({dense.shape[0]},{dense.shape[1]})")


def crow_indices_dtype(csr: torch.Tensor) -> torch.dtype:
    return csr.crow_indices().dtype


def _coo(csr: torch.Tensor):
    """CSR → (rows, col, val)（rows 按 nnz 展开; 与 thead-ppu 后端同式）。"""
    crow = csr.crow_indices().long()
    col = csr.col_indices().long()
    val = csr.values()
    rows = torch.repeat_interleave(
        torch.arange(csr.shape[0], device=col.device), crow[1:] - crow[:-1])
    return rows, col, val


def spmm(csr: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
    """P800 生产实现: index_add 组合 + fp32 累加（按元素数分块）。

    out[i, j] = Σ vals[r] · dense[col[r], j]——重复列索引自然累加（CSR 语义）,
    空行零贡献。fp32 累加后 cast 回值 dtype（与 CUDA 稀疏惯例一致; thead-ppu
    后端同款, bf16 逐加序噪声实测 0.0625）。
    """
    _validate(csr, dense)
    m, n = csr.shape[0], dense.shape[1]
    nnz = csr.values().shape[0]
    # 边界（评审 2026-11-30 第 2 点）: dense 末维 0（(m,0) 输出, 避免
    # CHUNK_ELEMS//0 除零）与 nnz=0（空 CSR, 零填充; 同时规避不分块时
    # step=nnz=0 的 range 步长 0）
    if n == 0:
        return torch.zeros(m, 0, dtype=csr.dtype, device=csr.device)
    if nnz == 0:
        return torch.zeros(m, n, dtype=csr.dtype, device=csr.device)
    rows, col, val = _coo(csr)
    out = torch.zeros(m, n, dtype=torch.float32, device=val.device)
    step = CHUNK_ELEMS // n if CHUNK_ELEMS else nnz
    step = max(1, step)
    for s in range(0, nnz, step):
        sl = slice(s, min(s + step, nnz))
        out.index_add_(0, rows[sl],
                       val[sl].float().unsqueeze(1)
                       * dense.float().index_select(0, col[sl]))
    return out.to(val.dtype)


def spmm_backward(csr: torch.Tensor, dense: torch.Tensor,
                  grad_out: torch.Tensor):
    """P800 反向: (d_vals, dB)——COO gather / index_add 组合（fp32 域, 分块同前向）。"""
    _validate(csr, dense)
    val = csr.values()
    nnz = val.shape[0]
    d_vals = torch.zeros(nnz, dtype=torch.float32, device=grad_out.device)
    dB = torch.zeros(dense.shape, dtype=torch.float32, device=dense.device)
    # 边界守卫（评审 2026-11-30 第 2 点）: nnz=0（不分块时 step=0 的
    # range 步长 0）与 dense 末维 0（CHUNK_ELEMS//0 除零）——零填充即
    # 数学结果（d_vals = Σ_j g·dense[col] 在 j=0 时恒 0）
    if nnz == 0 or dense.shape[1] == 0:
        return d_vals.to(val.dtype), dB.to(dense.dtype)
    rows, col, val = _coo(csr)
    step = max(1, CHUNK_ELEMS // dense.shape[1]) if CHUNK_ELEMS else nnz
    g = grad_out.contiguous().float()
    for s in range(0, nnz, step):
        sl = slice(s, min(s + step, nnz))
        d_vals[sl] = (g.index_select(0, rows[sl])
                      * dense.float().index_select(0, col[sl])).sum(-1)
        dB.index_add_(0, col[sl],
                      val[sl].float().unsqueeze(1) * g.index_select(0, rows[sl]))
    return d_vals.to(val.dtype), dB.to(dense.dtype)


# 注册守卫用能力探测声明 (attr, fn)（ops/embedding/kernel/p800_kunlunxin.py 同款）
_DEVICE_PROBE = ("cuda", (lambda: __import__("torch") and torch.cuda.is_available()))
