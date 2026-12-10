"""Ascend 910 CSR SpMM backend — index_add 组合（自建, 原生不可用）。

台账结论（issue #74）:
  - ``torch.sparse.mm(CSR, dense)`` 在 torch_npu 2.10.0 / CANN 9.0 **原生
    不可用**: 默认入口 ``aten::_sparse_mm`` 分解到 ``aten::addmm.out``，
    NPU 后端无 SparseCsr 计算 kernel（真机报
    ``Could not run 'aten::addmm.out' ... from the 'SparseCsrnpu' backend``;
    COO 路径同样 ``aten::addmm not supported on NPU``）;
  - 台账记载的训练回退路径 = COO gather + fp32 累加（index_add），本实现
    按同式自建: ``out[i] = Σ vals·dense[col]``，重复列自然累加、空行零贡献;
  - fp32 域累加后 cast 回值 dtype；按元素数分块控制 nnz×N 临时张量峰值
    （``SPMM_ASCEND_CHUNK_ELEMS``，默认 64M 个 fp32 ≈ 256 MiB）;
  - 反向 d_vals/dB 同用 COO 组合（fp32 域, 分块同前向）。
"""
from __future__ import annotations

import importlib.util
import os

import torch

PLATFORM = "ascend910"
SUPPORTED_DEVICE_TYPES = ("npu",)
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_HAS_ASCEND_STACK = None

CHUNK_ELEMS = int(os.environ.get("SPMM_ASCEND_CHUNK_ELEMS", str(1 << 26)))


def _has_ascend_stack() -> bool:
    global _HAS_ASCEND_STACK
    if _HAS_ASCEND_STACK is None:
        if importlib.util.find_spec("torch_npu") is None:
            _HAS_ASCEND_STACK = False
        else:
            try:
                import torch_npu  # noqa: F401

                _HAS_ASCEND_STACK = True
            except Exception:  # noqa: BLE001
                _HAS_ASCEND_STACK = False
    return _HAS_ASCEND_STACK


def _device_is_ascend(device: torch.device) -> bool:
    return device.type in SUPPORTED_DEVICE_TYPES and _has_ascend_stack()


def crow_indices_dtype(csr: torch.Tensor) -> torch.dtype:
    return csr.crow_indices().dtype


def _validate(csr: torch.Tensor, dense: torch.Tensor) -> None:
    if not _has_ascend_stack():
        raise RuntimeError(
            f"spmm 是 PLATFORM={PLATFORM!r} 绑定实现，当前环境无 torch_npu"
            "（见 ops/spmm/PLATFORM.md）")
    if not csr.is_sparse_csr:
        raise TypeError("spmm expects a CSR sparse tensor as self")
    for name, t in [("csr", csr), ("dense", dense)]:
        if not _device_is_ascend(t.device):
            raise RuntimeError(
                f"spmm 是 PLATFORM={PLATFORM!r} 绑定实现，"
                f"{name} 在 {t.device!r}（非 Ascend NPU）")
    if csr.dtype not in SUPPORTED_DTYPES:
        raise RuntimeError(
            f"spmm ascend backend 不支持 csr.dtype={csr.dtype}；"
            f"支持: {[str(d) for d in SUPPORTED_DTYPES]}")
    if dense.dtype not in SUPPORTED_DTYPES:
        raise RuntimeError(
            f"spmm ascend backend 不支持 dense.dtype={dense.dtype}；"
            f"支持: {[str(d) for d in SUPPORTED_DTYPES]}")
    if csr.dtype != dense.dtype:
        raise ValueError(
            f"spmm expects csr and dense to have the same dtype, got "
            f"{csr.dtype} and {dense.dtype}")
    if dense.layout != torch.strided:
        raise RuntimeError("spmm ascend backend requires a strided dense tensor")
    if crow_indices_dtype(csr) not in (torch.int32, torch.int64):
        raise RuntimeError(
            f"spmm ascend backend 不支持 CSR 索引 dtype="
            f"{crow_indices_dtype(csr)}")
    if csr.device != dense.device:
        raise RuntimeError(
            f"spmm device mismatch: csr={csr.device}, dense={dense.device}")
    if csr.shape[1] != dense.shape[0]:
        raise ValueError(
            f"spmm shape mismatch: csr ({csr.shape[0]},{csr.shape[1]}) @ "
            f"dense ({dense.shape[0]},{dense.shape[1]})")


def _coo(csr: torch.Tensor):
    """CSR → (rows, col, val)。

    rows 用 ``searchsorted(crow, arange(nnz), right=True)-1`` 生成——
    与 ``repeat_interleave(arange(m), crow.diff())`` 逐位等价（真机
    5.36M nnz 实证），但 CANN 上快约 23x（654ms → 28ms）；crow 非减
    是 CSR invariant。
    """
    crow = csr.crow_indices().long()
    col = csr.col_indices().long()
    val = csr.values()
    nnz = val.shape[0]
    if nnz == 0:
        return torch.empty(0, dtype=torch.int64, device=col.device), col, val
    idx = torch.arange(nnz, device=col.device)
    rows = torch.searchsorted(crow, idx, right=True) - 1
    return rows, col, val


def spmm(csr: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
    """index_add 组合 + fp32 累加（分块控制临时张量峰值）。"""
    _validate(csr, dense)
    m, n = csr.shape[0], dense.shape[1]
    nnz = csr.values().shape[0]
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
                  grad_out: torch.Tensor, need_vals: bool = True,
                  need_dense: bool = True):
    """反向: (d_vals, dB) —— COO gather / index_add 组合（fp32 域, 分块）。

    need_vals/need_dense 允许按 autograd 需求跳过半边计算（CSR values
    通常为常量, 训练只消费 dB——跳过 d_vals 可避免约一半无用归约）。
    """
    _validate(csr, dense)
    val = csr.values()
    nnz = val.shape[0]
    d_vals = (torch.zeros(nnz, dtype=torch.float32, device=grad_out.device)
              if need_vals else None)
    dB = (torch.zeros(dense.shape, dtype=torch.float32, device=dense.device)
          if need_dense else None)
    if nnz == 0 or dense.shape[1] == 0 or not (need_vals or need_dense):
        return ((d_vals.to(val.dtype) if d_vals is not None else None),
                (dB.to(dense.dtype) if dB is not None else None))
    rows, col, val = _coo(csr)
    step = max(1, CHUNK_ELEMS // dense.shape[1]) if CHUNK_ELEMS else nnz
    g = grad_out.contiguous().float()
    for s in range(0, nnz, step):
        sl = slice(s, min(s + step, nnz))
        if need_vals:
            d_vals[sl] = (g.index_select(0, rows[sl])
                          * dense.float().index_select(0, col[sl])).sum(-1)
        if need_dense:
            dB.index_add_(0, col[sl],
                          val[sl].float().unsqueeze(1)
                          * g.index_select(0, rows[sl]))
    return ((d_vals.to(val.dtype) if d_vals is not None else None),
            (dB.to(dense.dtype) if dB is not None else None))


_DEVICE_PROBE = ("npu", (lambda: __import__("torch") and torch.npu.is_available()))
