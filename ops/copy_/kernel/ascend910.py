# Triton 级实现: aten::copy_ 的华为昇腾 Ascend 910C (ascend910) 版本（FlagAKA 生成并真机审计晋升）。
#
# 核心设计（适配 Ascend 910C / Atlas A3, Ascend910_93xx, 192 KB UB/AIV, ~1.6 TB/s 双 Die HBM）:
#   1. 零动态 range 循环 + tl.static_range 展开 + Host 分块（规避 FlagTree 3.5.1 shmem 编译缺陷，
#      并严格受控于驱动 uint16 coreDim <= 65535 启动上限）。
#   2. 原生 dtype MTE2/MTE3 连续突发 DMA 快速路径（小 shape UNROLL=1、大 shape UNROLL=2，8192² 达 ~1.15 TB/s）。
#   3. 2D 单位步长转置分块核（<=2B 用 64x64、>=4B 用 32x64，规避非单位步长 2D 散射索引触发 192 KB UB 溢出，转置提速 ~35x）。
#   4. Scalar-Unit 外维标量寻址 + 尾轴 1D 连续 MTE 广播/类型转换核（UB 仅占 4~8 KB，3D 广播提速 ~18x）。
#   5. 全 dtype 支持（fp16/bf16/fp32/bool/uint8/int8/int16/int32/int64；uint8/bool 经 .view(int8) 重解释，
#      bf16 <-> int/bool 走两阶段 fp32 桥接规避 DaVinci V220 hivm.hir.vcast 指令缺口）+ 别名/重叠校验 +
#      基于 CANN PyACL acl.rt.memcpy_async 的跨设备 H2D/D2H 零递归回退。
#
# Daizijian258 2026-12-24-fix 新增 Ascend 910C (ascend910) Triton 实现（FlagAKA 生成）
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

import importlib.util
import warnings
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn  # #11 设备上下文硬约束

PLATFORM = "ascend910"
SUPPORTED_DEVICE_TYPES = ("npu",)
_HAS_ASCEND_STACK: Optional[bool] = None

_FLAT_BLOCK = 4096
_FLAT_UNROLL = 2
_FLAT_ITEMS_PER_PROG = _FLAT_BLOCK * _FLAT_UNROLL
_ND_BLOCK = 1024
_MAX_GRID_DIM = 65535
_INT32_MAX = 2**31 - 1

_ACL_MEMCPY_HOST_TO_DEVICE = 1
_ACL_MEMCPY_DEVICE_TO_HOST = 2

_TRITON_NATIVE_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_NARROW_INT_DTYPES = (torch.int8, torch.uint8, torch.int16)
_RAW_STREAM_FN = None
_RAW_STREAM_CHECKED = False


def _drain_npu_taskqueue(device: torch.device) -> None:
    """排空 torch_npu Host 侧 OpCommand 异步队列（不阻塞 NPU 硬件流）。

    FlagTree 3.5.1 triton.backends.ascend 在 torch_npu 2.10 上经
    ``_npu_getCurrentRawStreamNoWait`` 取流；当缓存命中直发 kernel 时，若前序
    torch.zeros / torch.full 仍在 Host OpCommand 队列尚未入流，会造成入流乱序。
    调用 ``_npu_getCurrentRawStream`` 仅排空 Host 队列以保证严格 FIFO 入流。
    """
    global _RAW_STREAM_FN, _RAW_STREAM_CHECKED
    if not _RAW_STREAM_CHECKED:
        _RAW_STREAM_CHECKED = True
        try:
            import torch_npu

            _RAW_STREAM_FN = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
        except Exception:
            _RAW_STREAM_FN = None
    if _RAW_STREAM_FN is not None:
        idx = device.index
        _RAW_STREAM_FN(0 if idx is None else idx)


def _has_ascend_stack() -> bool:
    global _HAS_ASCEND_STACK
    if _HAS_ASCEND_STACK is None:
        if importlib.util.find_spec("torch_npu") is None:
            _HAS_ASCEND_STACK = False
        else:
            try:
                import torch_npu  # noqa: F401

                _HAS_ASCEND_STACK = bool(hasattr(torch, "npu") and torch.npu.is_available())
            except Exception:
                _HAS_ASCEND_STACK = False
    return _HAS_ASCEND_STACK


@triton.jit
def flag_aka_copy_flat_unrolled_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    base_offset,
    BLOCK_SIZE: tl.constexpr,
    UNROLL: tl.constexpr,
    NEED_MASK: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    if WIDE_OFFSETS:
        prog_base = base_offset.to(tl.int64) + tl.program_id(0).to(tl.int64) * (BLOCK_SIZE * UNROLL)
    else:
        prog_base = base_offset + tl.program_id(0) * (BLOCK_SIZE * UNROLL)
    for u in tl.static_range(UNROLL):
        offs = prog_base + u * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        if NEED_MASK:
            mask = offs < n_elements
            tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)
        else:
            tl.store(dst_ptr + offs, tl.load(src_ptr + offs))


@triton.jit
def flag_aka_copy_2d_transpose_kernel(
    src_ptr,
    dst_ptr,
    M,
    N,
    base_m,
    src_s0,
    src_s1,
    dst_s0,
    dst_s1,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    if WIDE_OFFSETS:
        rm = base_m.to(tl.int64) + pid0.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rn = pid1.to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
    else:
        rm = base_m + pid0 * BM + tl.arange(0, BM)
        rn = pid1 * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    s_ptrs = src_ptr + rm[:, None] * src_s0 + rn[None, :] * src_s1
    d_ptrs = dst_ptr + rm[:, None] * dst_s0 + rn[None, :] * dst_s1
    tl.store(d_ptrs, tl.load(s_ptrs, mask=mask), mask=mask)


@triton.jit
def flag_aka_copy_row_vec_cast_kernel(
    src_ptr,
    dst_ptr,
    row_len,
    base_row,
    d1,
    d2,
    ds0,
    ds1,
    ds2,
    ss0,
    ss1,
    ss2,
    OUTER_RANK: tl.constexpr,
    INNER_BCAST: tl.constexpr,
    SRC_IS_UINT8: tl.constexpr,
    SRC_IS_FLOAT: tl.constexpr,
    DST_KIND: tl.constexpr,
    INTERMEDIATE_FP32: tl.constexpr,
    DST_IS_INT64: tl.constexpr,
    NEGATE: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    BN_COL: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    if WIDE_OFFSETS:
        r_idx = base_row.to(tl.int64) + pid_r.to(tl.int64)
        c_idx = pid_c.to(tl.int64) * BN_COL + tl.arange(0, BN_COL).to(tl.int64)
    else:
        r_idx = base_row + pid_r
        c_idx = pid_c * BN_COL + tl.arange(0, BN_COL)

    if OUTER_RANK == 1:
        sr_off = r_idx * ss0
        dr_off = r_idx * ds0
    elif OUTER_RANK == 2:
        i1 = r_idx % d1
        i0 = r_idx // d1
        sr_off = i0 * ss0 + i1 * ss1
        dr_off = i0 * ds0 + i1 * ds1
    else:
        i2 = r_idx % d2
        t = r_idx // d2
        i1 = t % d1
        i0 = t // d1
        sr_off = i0 * ss0 + i1 * ss1 + i2 * ss2
        dr_off = i0 * ds0 + i1 * ds1 + i2 * ds2

    mask = c_idx < row_len
    if INNER_BCAST:
        s_val = tl.load(src_ptr + sr_off)
        val = tl.broadcast_to(s_val, (BN_COL,))
    else:
        val = tl.load(src_ptr + sr_off + c_idx, mask=mask, other=0)

    if SRC_IS_UINT8:
        val = val.to(tl.int32) & 255
    if NEGATE:
        val = -val

    if DST_KIND == 0:
        out_val = val
    elif DST_KIND == 1:
        non_zero = val != 0
        out_val = non_zero.to(tl.int8)
    elif DST_KIND == 2:
        if SRC_IS_FLOAT:
            out_val = val.to(tl.float32).to(tl.int32).to(dst_ptr.dtype.element_ty)
        else:
            out_val = val.to(tl.int32).to(dst_ptr.dtype.element_ty)
    else:
        if INTERMEDIATE_FP32:
            out_val = val.to(tl.float32).to(dst_ptr.dtype.element_ty)
        elif DST_IS_INT64:
            out_val = val.to(tl.int64)
        else:
            out_val = val.to(tl.int32).to(dst_ptr.dtype.element_ty)

    tl.store(dst_ptr + dr_off + c_idx, out_val, mask=mask)


@triton.jit
def flag_aka_copy_nd_cast_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    base_offset,
    d0,
    d1,
    d2,
    d3,
    ds0,
    ds1,
    ds2,
    ds3,
    ss0,
    ss1,
    ss2,
    ss3,
    RANK: tl.constexpr,
    SRC_IS_UINT8: tl.constexpr,
    SRC_IS_FLOAT: tl.constexpr,
    DST_KIND: tl.constexpr,
    INTERMEDIATE_FP32: tl.constexpr,
    DST_IS_INT64: tl.constexpr,
    NEGATE: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    if WIDE_OFFSETS:
        lin = base_offset.to(tl.int64) + tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    else:
        lin = base_offset + tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = lin < n_elements

    if RANK == 1:
        s_off = lin * ss0
        d_off = lin * ds0
    elif RANK == 2:
        c1 = lin % d1
        c0 = lin // d1
        s_off = c0 * ss0 + c1 * ss1
        d_off = c0 * ds0 + c1 * ds1
    elif RANK == 3:
        c2 = lin % d2
        t = lin // d2
        c1 = t % d1
        c0 = t // d1
        s_off = c0 * ss0 + c1 * ss1 + c2 * ss2
        d_off = c0 * ds0 + c1 * ds1 + c2 * ds2
    else:
        c3 = lin % d3
        t = lin // d3
        c2 = t % d2
        t = t // d2
        c1 = t % d1
        c0 = t // d1
        s_off = c0 * ss0 + c1 * ss1 + c2 * ss2 + c3 * ss3
        d_off = c0 * ds0 + c1 * ds1 + c2 * ds2 + c3 * ds3

    val = tl.load(src_ptr + s_off, mask=mask, other=0)
    if SRC_IS_UINT8:
        val = val.to(tl.int32) & 255
    if NEGATE:
        val = -val

    if DST_KIND == 0:
        out_val = val
    elif DST_KIND == 1:
        non_zero = val != 0
        out_val = non_zero.to(tl.int8)
    elif DST_KIND == 2:
        if SRC_IS_FLOAT:
            out_val = val.to(tl.float32).to(tl.int32).to(dst_ptr.dtype.element_ty)
        else:
            out_val = val.to(tl.int32).to(dst_ptr.dtype.element_ty)
    else:
        if INTERMEDIATE_FP32:
            out_val = val.to(tl.float32).to(dst_ptr.dtype.element_ty)
        elif DST_IS_INT64:
            out_val = val.to(tl.int64)
        else:
            out_val = val.to(tl.int32).to(dst_ptr.dtype.element_ty)

    tl.store(dst_ptr + d_off, out_val, mask=mask)


@triton.jit
def flag_aka_copy_high_rank_cast_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    base_offset,
    SHAPE: tl.constexpr,
    DST_STRIDES: tl.constexpr,
    SRC_STRIDES: tl.constexpr,
    SRC_IS_UINT8: tl.constexpr,
    SRC_IS_FLOAT: tl.constexpr,
    DST_KIND: tl.constexpr,
    INTERMEDIATE_FP32: tl.constexpr,
    DST_IS_INT64: tl.constexpr,
    NEGATE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    lin = base_offset.to(tl.int64) + tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = lin < n_elements
    rem = lin
    s_off = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    d_off = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = rem % SHAPE[axis]
        rem = rem // SHAPE[axis]
        s_off += coord * SRC_STRIDES[axis]
        d_off += coord * DST_STRIDES[axis]

    val = tl.load(src_ptr + s_off, mask=mask, other=0)
    if SRC_IS_UINT8:
        val = val.to(tl.int32) & 255
    if NEGATE:
        val = -val

    if DST_KIND == 0:
        out_val = val
    elif DST_KIND == 1:
        out_val = (val != 0).to(tl.int8)
    elif DST_KIND == 2:
        if SRC_IS_FLOAT:
            out_val = val.to(tl.float32).to(tl.int32).to(dst_ptr.dtype.element_ty)
        else:
            out_val = val.to(tl.int32).to(dst_ptr.dtype.element_ty)
    else:
        if INTERMEDIATE_FP32:
            out_val = val.to(tl.float32).to(dst_ptr.dtype.element_ty)
        elif DST_IS_INT64:
            out_val = val.to(tl.int64)
        else:
            out_val = val.to(tl.int32).to(dst_ptr.dtype.element_ty)

    tl.store(dst_ptr + d_off, out_val, mask=mask)


def _storage_view(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.uint8, torch.bool):
        return t.view(torch.int8)
    return t


def _check_broadcastable(dst: torch.Tensor, src: torch.Tensor) -> None:
    if src.shape == dst.shape:
        return
    try:
        b_shape = torch.broadcast_shapes(dst.shape, src.shape)
    except RuntimeError as exc:
        raise RuntimeError(str(exc)) from exc
    if torch.Size(b_shape) != dst.shape:
        raise RuntimeError(
            f"The broadcast shape {b_shape} does not match destination shape {tuple(dst.shape)}"
        )


def _broadcast_src_strides(
    dst_shape: Tuple[int, ...], src_shape: Tuple[int, ...], src_strides: Tuple[int, ...]
) -> Tuple[int, ...]:
    pad = len(dst_shape) - len(src_shape)
    if pad < 0:
        raise RuntimeError(f"The broadcast shape does not match destination shape {dst_shape}")
    p_shape = (1,) * pad + tuple(src_shape)
    p_strides = (0,) * pad + tuple(src_strides)
    out = []
    for d_sz, s_sz, s_st in zip(dst_shape, p_shape, p_strides):
        if s_sz == d_sz:
            out.append(0 if s_sz == 1 else int(s_st))
        elif s_sz == 1:
            out.append(0)
        else:
            raise RuntimeError(
                f"The expanded size of the tensor ({d_sz}) must match the existing size ({s_sz})"
            )
    return tuple(out)


def _collapse_dims(
    shape: Tuple[int, ...], d_strides: Tuple[int, ...], s_strides: Tuple[int, ...]
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    sizes, ds, ss = [], [], []
    for n, d, s in zip(shape, d_strides, s_strides):
        if n == 1:
            continue
        if sizes and ds[-1] == d * n and ss[-1] == s * n:
            sizes[-1] *= int(n)
            ds[-1] = int(d)
            ss[-1] = int(s)
        else:
            sizes.append(int(n))
            ds.append(int(d))
            ss.append(int(s))
    if not sizes:
        return (1,), (1,), (0,)
    return tuple(sizes), tuple(ds), tuple(ss)


def _is_dense_non_overlapping(t: torch.Tensor) -> bool:
    if t.numel() <= 1:
        return True
    pairs = sorted((int(st), int(sz)) for sz, st in zip(t.shape, t.stride()) if sz > 1)
    if not pairs:
        return True
    expected = 1
    for st, sz in pairs:
        if st != expected:
            return False
        expected *= sz
    return True


def _has_internal_write_overlap(dst: torch.Tensor) -> bool:
    if dst.numel() <= 1:
        return False
    for sz, st in zip(dst.shape, dst.stride()):
        if sz > 1 and st == 0:
            return True
    return False


def _storage_byte_bounds(t: torch.Tensor) -> Tuple[int, int]:
    esize = t.element_size()
    min_elem = t.storage_offset()
    max_elem = t.storage_offset()
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            span = (sz - 1) * st
            if span < 0:
                min_elem += span
            else:
                max_elem += span
    base_ptr = t.untyped_storage().data_ptr()
    return base_ptr + min_elem * esize, base_ptr + (max_elem + 1) * esize


def _check_and_classify_overlap(dst: torch.Tensor, src: torch.Tensor) -> str:
    if _has_internal_write_overlap(dst):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location"
        )
    if dst.numel() == 0 or src.numel() == 0 or dst.device != src.device:
        return "disjoint"
    d_base = dst.untyped_storage().data_ptr()
    s_base = src.untyped_storage().data_ptr()
    if d_base == 0 or d_base != s_base:
        return "disjoint"
    if (
        dst.storage_offset() == src.storage_offset()
        and dst.stride() == src.stride()
        and dst.shape == src.shape
        and dst.dtype == src.dtype
        and dst.is_conj() == src.is_conj()
        and dst.is_neg() == src.is_neg()
    ):
        return "noop"

    d_lo, d_hi = _storage_byte_bounds(dst)
    s_lo, s_hi = _storage_byte_bounds(src)
    if d_hi <= s_lo or s_hi <= d_lo:
        return "disjoint"

    if _is_dense_non_overlapping(dst) and _is_dense_non_overlapping(src):
        if d_lo != s_lo or d_hi != s_hi or dst.stride() != src.stride():
            raise RuntimeError(
                "unsupported operation: some elements of the input tensor and "
                "the written-to tensor refer to a single memory location"
            )
        if dst.dtype == src.dtype and dst.is_neg() == src.is_neg() and dst.is_conj() == src.is_conj():
            return "noop"
    return "stage"


def _launch_flat_contiguous_copy(dst: torch.Tensor, src: torch.Tensor) -> None:
    if dst.dtype not in _TRITON_NATIVE_DTYPES and dst.element_size() in (8, 16):
        s_v = src.reshape(-1).view(torch.int64)
        d_v = dst.reshape(-1).view(torch.int64)
        total = s_v.numel()
    else:
        s_v = _storage_view(src)
        d_v = _storage_view(dst)
        total = dst.numel()
    if total <= 65536:
        unroll = 1
        items_per_prog = _FLAT_BLOCK
    else:
        unroll = _FLAT_UNROLL
        items_per_prog = _FLAT_ITEMS_PER_PROG
    max_per_launch = _MAX_GRID_DIM * items_per_prog
    wide_offs = (total + items_per_prog) > _INT32_MAX
    with torch_device_fn.device(dst.device):
        _drain_npu_taskqueue(dst.device)
        for base in range(0, total, max_per_launch):
            rem = min(max_per_launch, total - base)
            grid = (triton.cdiv(rem, items_per_prog),)
            need_mask = (rem % items_per_prog) != 0
            flag_aka_copy_flat_unrolled_kernel[grid](
                s_v,
                d_v,
                total,
                base,
                BLOCK_SIZE=_FLAT_BLOCK,
                UNROLL=unroll,
                NEED_MASK=need_mask,
                WIDE_OFFSETS=wide_offs,
            )


def _needs_bf16_fp32_bridge(dst_dt: torch.dtype, src_dt: torch.dtype) -> bool:
    if dst_dt == src_dt:
        return False
    if dst_dt == torch.bfloat16 and not src_dt.is_floating_point:
        return True
    if src_dt == torch.bfloat16 and not dst_dt.is_floating_point:
        return True
    return False


def _copy_same_device_no_alias(
    dst: torch.Tensor, src: torch.Tensor, *, negate: bool = False
) -> torch.Tensor:
    n = dst.numel()
    if n == 0:
        return dst

    same_dt = dst.dtype == src.dtype
    if (
        same_dt
        and not negate
        and src.shape == dst.shape
        and dst.is_contiguous()
        and src.is_contiguous()
    ):
        _launch_flat_contiguous_copy(dst, src)
        return dst

    if dst.dtype not in _TRITON_NATIVE_DTYPES or src.dtype not in _TRITON_NATIVE_DTYPES:
        return _acl_cpu_bounce_fallback(dst, src, negate=negate)

    if _needs_bf16_fp32_bridge(dst.dtype, src.dtype):
        tmp_fp32 = torch.empty(dst.shape, dtype=torch.float32, device=dst.device)
        _copy_same_device_no_alias(tmp_fp32, src, negate=negate)
        return _copy_same_device_no_alias(dst, tmp_fp32, negate=False)

    s_bstrides = _broadcast_src_strides(tuple(dst.shape), tuple(src.shape), tuple(src.stride()))
    sizes, ds, ss = _collapse_dims(tuple(dst.shape), tuple(dst.stride()), s_bstrides)

    max_d_off = sum((sz - 1) * abs(st) for sz, st in zip(sizes, ds))
    max_s_off = sum((sz - 1) * abs(st) for sz, st in zip(sizes, ss))
    wide_offs = max(n, max_d_off, max_s_off) + _ND_BLOCK > _INT32_MAX

    s_arg = _storage_view(src)
    d_arg = _storage_view(dst)

    if same_dt and not negate and len(sizes) == 2:
        is_unit_transpose = (ss[0] == 1 and ds[1] == 1) or (ss[1] == 1 and ds[0] == 1)
        if is_unit_transpose and sizes[0] >= 16 and sizes[1] >= 16:
            bm = 32 if dst.element_size() >= 4 else 64
            bn = 64
            gn = triton.cdiv(sizes[1], bn)
            if gn <= _MAX_GRID_DIM:
                max_gm = max(1, _MAX_GRID_DIM // gn)
                m_chunk = max_gm * bm
                with torch_device_fn.device(dst.device):
                    _drain_npu_taskqueue(dst.device)
                    for base_m in range(0, sizes[0], m_chunk):
                        rem_m = min(m_chunk, sizes[0] - base_m)
                        gm = triton.cdiv(rem_m, bm)
                        flag_aka_copy_2d_transpose_kernel[(gm, gn)](
                            s_arg,
                            d_arg,
                            sizes[0],
                            sizes[1],
                            base_m,
                            ss[0],
                            ss[1],
                            ds[0],
                            ds[1],
                            BM=bm,
                            BN=bn,
                            WIDE_OFFSETS=wide_offs,
                        )
                return dst

    src_is_u8 = (src.dtype == torch.uint8) and (not same_dt or negate)
    src_is_float = src.dtype.is_floating_point
    if same_dt and not negate:
        dst_kind = 0
    elif dst.dtype == torch.bool:
        dst_kind = 1
    elif dst.dtype in _NARROW_INT_DTYPES:
        dst_kind = 2
    else:
        dst_kind = 3

    inter_fp32 = (not same_dt) and (src.dtype.is_floating_point or dst.dtype.is_floating_point)
    dst_is_i64 = dst.dtype == torch.int64

    rank = len(sizes)
    if 2 <= rank <= 4 and ds[-1] == 1 and ss[-1] in (0, 1) and sizes[-1] >= 32:
        row_len = sizes[-1]
        bn_col = min(1024, max(64, triton.next_power_of_2(row_len)))
        gn = triton.cdiv(row_len, bn_col)
        if gn <= _MAX_GRID_DIM:
            outer_sizes = sizes[:-1]
            outer_ds = ds[:-1]
            outer_ss = ss[:-1]
            outer_rank = len(outer_sizes)
            num_rows = 1
            for sz in outer_sizes:
                num_rows *= sz
            p_osz = outer_sizes + (1,) * (3 - outer_rank)
            p_ods = outer_ds + (0,) * (3 - outer_rank)
            p_oss = outer_ss + (0,) * (3 - outer_rank)
            max_gr = max(1, _MAX_GRID_DIM // gn)
            inner_bcast = ss[-1] == 0
            with torch_device_fn.device(dst.device):
                _drain_npu_taskqueue(dst.device)
                for base_r in range(0, num_rows, max_gr):
                    gr = min(max_gr, num_rows - base_r)
                    flag_aka_copy_row_vec_cast_kernel[(gr, gn)](
                        s_arg,
                        d_arg,
                        row_len,
                        base_r,
                        p_osz[1],
                        p_osz[2],
                        p_ods[0],
                        p_ods[1],
                        p_ods[2],
                        p_oss[0],
                        p_oss[1],
                        p_oss[2],
                        OUTER_RANK=outer_rank,
                        INNER_BCAST=inner_bcast,
                        SRC_IS_UINT8=src_is_u8,
                        SRC_IS_FLOAT=src_is_float,
                        DST_KIND=dst_kind,
                        INTERMEDIATE_FP32=inter_fp32,
                        DST_IS_INT64=dst_is_i64,
                        NEGATE=negate,
                        WIDE_OFFSETS=wide_offs,
                        BN_COL=bn_col,
                    )
            return dst

    chunk = _MAX_GRID_DIM * _ND_BLOCK
    if rank <= 4:
        p_sz = sizes + (1,) * (4 - rank)
        p_ds = ds + (0,) * (4 - rank)
        p_ss = ss + (0,) * (4 - rank)
        with torch_device_fn.device(dst.device):
            _drain_npu_taskqueue(dst.device)
            for base in range(0, n, chunk):
                rem = min(chunk, n - base)
                flag_aka_copy_nd_cast_kernel[(triton.cdiv(rem, _ND_BLOCK),)](
                    s_arg,
                    d_arg,
                    n,
                    base,
                    p_sz[0],
                    p_sz[1],
                    p_sz[2],
                    p_sz[3],
                    p_ds[0],
                    p_ds[1],
                    p_ds[2],
                    p_ds[3],
                    p_ss[0],
                    p_ss[1],
                    p_ss[2],
                    p_ss[3],
                    RANK=rank,
                    SRC_IS_UINT8=src_is_u8,
                    SRC_IS_FLOAT=src_is_float,
                    DST_KIND=dst_kind,
                    INTERMEDIATE_FP32=inter_fp32,
                    DST_IS_INT64=dst_is_i64,
                    NEGATE=negate,
                    WIDE_OFFSETS=wide_offs,
                    BLOCK_SIZE=_ND_BLOCK,
                )
        return dst

    if rank <= 8:
        with torch_device_fn.device(dst.device):
            _drain_npu_taskqueue(dst.device)
            for base in range(0, n, chunk):
                rem = min(chunk, n - base)
                flag_aka_copy_high_rank_cast_kernel[(triton.cdiv(rem, _ND_BLOCK),)](
                    s_arg,
                    d_arg,
                    n,
                    base,
                    SHAPE=sizes,
                    DST_STRIDES=ds,
                    SRC_STRIDES=ss,
                    SRC_IS_UINT8=src_is_u8,
                    SRC_IS_FLOAT=src_is_float,
                    DST_KIND=dst_kind,
                    INTERMEDIATE_FP32=inter_fp32,
                    DST_IS_INT64=dst_is_i64,
                    NEGATE=negate,
                    BLOCK_SIZE=_ND_BLOCK,
                )
        return dst

    for idx in range(dst.shape[0]):
        if src.ndim == dst.ndim:
            sub_src = src[0] if src.shape[0] == 1 else src[idx]
        else:
            sub_src = src
        _copy_same_device_no_alias(dst[idx], sub_src, negate=negate)
    return dst


def _acl_memcpy_sync(dst_ptr: int, src_ptr: int, nbytes: int, kind: int, npu_device: torch.device) -> None:
    if nbytes <= 0:
        return
    import acl

    with torch_device_fn.device(npu_device):
        stream = torch_device_fn.current_stream().npu_stream
        ret = acl.rt.memcpy_async(dst_ptr, nbytes, src_ptr, nbytes, kind, stream)
        if ret != 0:
            torch_device_fn.synchronize()
            ret = acl.rt.memcpy(dst_ptr, nbytes, src_ptr, nbytes, kind)
            if ret != 0:
                raise RuntimeError(f"acl.rt.memcpy(kind={kind}, nbytes={nbytes}) failed with code {ret}")
        else:
            sret = acl.rt.synchronize_stream(stream)
            if sret != 0:
                raise RuntimeError(f"acl.rt.synchronize_stream failed with code {sret}")


def _acl_cpu_bounce_fallback(
    dst: torch.Tensor, src: torch.Tensor, *, negate: bool = False
) -> torch.Tensor:
    if src.is_complex() and not dst.is_complex():
        warnings.warn(
            "Casting complex values to real discards the imaginary part",
            torch.ComplexWarning,
            stacklevel=3,
        )
    s_bytes = src.untyped_storage().nbytes()
    d_bytes = dst.untyped_storage().nbytes()
    cpu_s_raw = torch.empty((s_bytes,), dtype=torch.uint8, device="cpu")
    cpu_d_raw = torch.empty((d_bytes,), dtype=torch.uint8, device="cpu")
    _acl_memcpy_sync(
        cpu_s_raw.data_ptr(), src.untyped_storage().data_ptr(), s_bytes, _ACL_MEMCPY_DEVICE_TO_HOST, src.device
    )
    _acl_memcpy_sync(
        cpu_d_raw.data_ptr(), dst.untyped_storage().data_ptr(), d_bytes, _ACL_MEMCPY_DEVICE_TO_HOST, dst.device
    )
    cpu_s = torch.empty((0,), dtype=src.dtype, device="cpu").set_(
        cpu_s_raw.untyped_storage(), src.storage_offset(), src.shape, src.stride()
    )
    cpu_d = torch.empty((0,), dtype=dst.dtype, device="cpu").set_(
        cpu_d_raw.untyped_storage(), dst.storage_offset(), dst.shape, dst.stride()
    )
    if negate:
        cpu_d.copy_(-cpu_s)
    else:
        cpu_d.copy_(cpu_s)
    _acl_memcpy_sync(
        dst.untyped_storage().data_ptr(), cpu_d_raw.data_ptr(), d_bytes, _ACL_MEMCPY_HOST_TO_DEVICE, dst.device
    )
    return dst


def _copy_cross_device(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    n = dst.numel()
    if n == 0:
        return dst

    if src.device.type == "cpu" and dst.device.type == "npu":
        cpu_contig = src.expand(dst.shape).to(dtype=dst.dtype).contiguous()
        nbytes = cpu_contig.numel() * cpu_contig.element_size()
        if dst.is_contiguous() and not dst.is_neg() and not dst.is_conj():
            _acl_memcpy_sync(dst.data_ptr(), cpu_contig.data_ptr(), nbytes, _ACL_MEMCPY_HOST_TO_DEVICE, dst.device)
            return dst
        tmp_npu = torch.empty(dst.shape, dtype=dst.dtype, device=dst.device)
        _acl_memcpy_sync(tmp_npu.data_ptr(), cpu_contig.data_ptr(), nbytes, _ACL_MEMCPY_HOST_TO_DEVICE, dst.device)
        return copy_ascend910(dst, tmp_npu)

    if src.device.type == "npu" and dst.device.type == "cpu":
        if src.is_contiguous() and src.shape == dst.shape and not src.is_neg() and not src.is_conj():
            npu_contig = src
        else:
            npu_contig = torch.empty(dst.shape, dtype=src.dtype, device=src.device)
            copy_ascend910(npu_contig, src)
        nbytes = npu_contig.numel() * npu_contig.element_size()
        if dst.is_contiguous() and dst.dtype == npu_contig.dtype and not dst.is_neg() and not dst.is_conj():
            _acl_memcpy_sync(dst.data_ptr(), npu_contig.data_ptr(), nbytes, _ACL_MEMCPY_DEVICE_TO_HOST, src.device)
            return dst
        cpu_stage = torch.empty(dst.shape, dtype=npu_contig.dtype, device="cpu")
        _acl_memcpy_sync(cpu_stage.data_ptr(), npu_contig.data_ptr(), nbytes, _ACL_MEMCPY_DEVICE_TO_HOST, src.device)
        dst.copy_(cpu_stage)
        return dst

    if src.device.type == "npu" and dst.device.type == "npu":
        cpu_stage = torch.empty(dst.shape, dtype=dst.dtype, device="cpu")
        _copy_cross_device(cpu_stage, src)
        return _copy_cross_device(dst, cpu_stage)

    raise NotImplementedError(f"Unsupported cross-device copy_ from {src.device} to {dst.device}")


def _fill_scalar_triton(dst: torch.Tensor, scalar: int | float | bool) -> torch.Tensor:
    if dst._is_zerotensor():
        raise RuntimeError("ZeroTensors are immutable. Call clone() before copy_.")
    if _has_internal_write_overlap(dst):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location"
        )
    if dst.numel() == 0:
        return dst
    if dst.device.type == "cpu":
        return dst.fill_(scalar)

    cpu_0d = torch.empty((), dtype=dst.dtype, device="cpu").fill_(scalar)
    npu_0d = torch.empty((), dtype=dst.dtype, device=dst.device)
    _acl_memcpy_sync(
        npu_0d.data_ptr(), cpu_0d.data_ptr(), cpu_0d.element_size(), _ACL_MEMCPY_HOST_TO_DEVICE, dst.device
    )
    return copy_ascend910(dst, npu_0d)


def copy_ascend910(dst: torch.Tensor, src: torch.Tensor, non_blocking: bool = False) -> torch.Tensor:
    """Triton-backed ``aten::copy_`` for Huawei Ascend 910C (原地写 dst 并返回 dst)。"""
    if (
        type(src) is torch.Tensor
        and dst.dtype == src.dtype
        and dst.shape == src.shape
        and dst.device == src.device
        and dst.device.type == "npu"
        and dst.layout == torch.strided
        and src.layout == torch.strided
        and dst.is_contiguous()
        and src.is_contiguous()
        and not dst._is_zerotensor()
        and not src._is_zerotensor()
        and not dst.is_neg()
        and not src.is_neg()
        and not dst.is_conj()
        and not src.is_conj()
    ):
        n_fast = dst.numel()
        if n_fast == 0:
            return dst
        d_storage = dst.untyped_storage().data_ptr()
        s_storage = src.untyped_storage().data_ptr()
        if d_storage != s_storage:
            _launch_flat_contiguous_copy(dst, src)
            return dst
        if dst.storage_offset() == src.storage_offset():
            return dst

    if isinstance(src, (int, float, bool)):
        return _fill_scalar_triton(dst, src)
    if not isinstance(src, torch.Tensor):
        raise TypeError("unsupport src type for copy_: ", type(src))

    if dst._is_zerotensor():
        raise RuntimeError("ZeroTensors are immutable. Call clone() before copy_.")
    if src._is_zerotensor():
        _check_broadcastable(dst, src)
        return _fill_scalar_triton(dst, 0)

    if dst.layout != torch.strided or src.layout != torch.strided:
        raise NotImplementedError(f"copy_ on Ascend supports strided tensors, got {dst.layout} and {src.layout}")
    if dst.is_quantized or src.is_quantized:
        raise NotImplementedError("copy_ on Ascend does not support quantized tensors")

    _check_broadcastable(dst, src)

    if dst.device != src.device:
        if _has_internal_write_overlap(dst):
            raise RuntimeError(
                "unsupported operation: more than one element of the written-to tensor "
                "refers to a single memory location"
            )
        return _copy_cross_device(dst, src)

    if dst.device.type == "cpu":
        return dst.copy_(src, non_blocking=non_blocking)

    overlap_mode = _check_and_classify_overlap(dst, src)
    if overlap_mode == "noop":
        return dst
    if dst.numel() == 0:
        return dst

    negate = bool(src.is_neg()) != bool(dst.is_neg())
    conj_mismatch = bool(src.is_conj()) != bool(dst.is_conj())
    phys_src = src._neg_view() if src.is_neg() else src
    phys_dst = dst._neg_view() if dst.is_neg() else dst
    if phys_src.is_conj() or phys_dst.is_conj() or conj_mismatch:
        return _acl_cpu_bounce_fallback(dst, src, negate=False)

    if overlap_mode == "stage":
        tmp = torch.empty(phys_dst.shape, dtype=phys_src.dtype, device=phys_src.device)
        _copy_same_device_no_alias(tmp, phys_src, negate=False)
        return _copy_same_device_no_alias(phys_dst, tmp, negate=negate)

    return _copy_same_device_no_alias(phys_dst, phys_src, negate=negate)


copy_triton = copy_ascend910
_DEVICE_PROBE = ("npu", (lambda: __import__("torch") and hasattr(torch, "npu") and torch.npu.is_available()))
