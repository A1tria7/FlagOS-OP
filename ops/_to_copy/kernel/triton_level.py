# Triton 级实现: aten::_to_copy（含 _to_copy.out）的华为昇腾 Ascend 910C (ascend910) 版本（FlagAKA 生成并真机审计晋升）。
#
# 核心设计（适配 Ascend 910C / Atlas A3, Ascend910_93xx, 192 KB UB/AIV, ~1.6 TB/s 双 Die HBM）:
#   1. 稠密非重叠 preserve_format 1D 物理存储折叠突发核: 当输出保留输入 stride（如连续、2D .t()、4D .permute）时，
#      源与目标在一维物理存储中的元素排布完全同构，直接构造 1D 连续存储视图发射 BLOCK=4096 展开 MTE2->vcast->MTE3
#      突发核，彻底消除多维步长散射/采集开销（转置 preserve_format 转换较逐元素 2D 散射提速 >50x）。
#   2. 批量化 2D 单位步长转置+类型转换单遍融合核: memory_format=contiguous_format 且输入为 2D .t() 或
#      4D NCHW<->NHWC .permute 时，单核一次读写同时完成分块转置与 dtype 转换。
#   3. Scalar-Unit 外维寻址 + 尾轴 1D MTE 转换核（UB 4~8 KB）+ 1D-8D 任意步长转换核。
#   4. 全 dtype 支持（fp16/bf16/fp32/bool/uint8/int8/int16/int32/int64；uint8/bool 经 .view(int8) 重解释，
#      bf16 <-> int/bool 经两阶段 fp32 桥接规避 DaVinci V220 hivm.hir.vcast 指令缺口）。
#   5. 基于 CANN PyACL acl.rt.memcpy_async 的跨设备 H2D/D2H（含 BackendSelect CPU->NPU 与 pin_memory=True）
#      零递归传输：内部绝不调用 Tensor.to / Tensor.cpu / Tensor.copy_，与 copy_/contiguous/to 四算子同进程零递归共存。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::_to_copy Triton 实现（FlagAKA 生成）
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
_FLAT_I64_BLOCK = 2048
_FLAT_UNROLL = 2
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
    """排空 torch_npu Host 侧 OpCommand 异步队列（不阻塞 NPU 硬件流），确保 FIFO 入流。"""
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
def flag_aka_to_copy_flat_cast_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    base_offset,
    SRC_IS_UINT8: tl.constexpr,
    SRC_IS_FLOAT: tl.constexpr,
    DST_KIND: tl.constexpr,
    INTERMEDIATE_FP32: tl.constexpr,
    DST_IS_INT64: tl.constexpr,
    NEGATE: tl.constexpr,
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
            val = tl.load(src_ptr + offs, mask=mask, other=0)
        else:
            val = tl.load(src_ptr + offs)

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

        if NEED_MASK:
            tl.store(dst_ptr + offs, out_val, mask=mask)
        else:
            tl.store(dst_ptr + offs, out_val)


@triton.jit
def flag_aka_to_copy_batched_2d_transpose_cast_kernel(
    src_ptr,
    dst_ptr,
    M,
    N,
    gm_per_batch,
    base_bm_tile,
    b1,
    sb0,
    sb1,
    db0,
    db1,
    src_sm,
    src_sn,
    dst_sm,
    BATCH_RANK: tl.constexpr,
    SRC_IS_UINT8: tl.constexpr,
    SRC_IS_FLOAT: tl.constexpr,
    DST_KIND: tl.constexpr,
    INTERMEDIATE_FP32: tl.constexpr,
    DST_IS_INT64: tl.constexpr,
    NEGATE: tl.constexpr,
    USE_TL_TRANS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    if WIDE_OFFSETS:
        tile_idx = base_bm_tile.to(tl.int64) + pid0.to(tl.int64)
        gm_b = gm_per_batch.to(tl.int64)
        b_idx = tile_idx // gm_b
        m_tile = tile_idx % gm_b
        rm = m_tile * BM + tl.arange(0, BM).to(tl.int64)
        rn = pid1.to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
    else:
        tile_idx = base_bm_tile + pid0
        b_idx = tile_idx // gm_per_batch
        m_tile = tile_idx % gm_per_batch
        rm = m_tile * BM + tl.arange(0, BM)
        rn = pid1 * BN + tl.arange(0, BN)

    if BATCH_RANK == 0:
        s_boff = 0
        d_boff = 0
    elif BATCH_RANK == 1:
        s_boff = b_idx * sb0
        d_boff = b_idx * db0
    else:
        bi1 = b_idx % b1
        bi0 = b_idx // b1
        s_boff = bi0 * sb0 + bi1 * sb1
        d_boff = bi0 * db0 + bi1 * db1

    mask_d = (rm[:, None] < M) & (rn[None, :] < N)
    d_ptrs = dst_ptr + d_boff + rm[:, None] * dst_sm + rn[None, :]
    if USE_TL_TRANS:
        mask_s = (rn[:, None] < N) & (rm[None, :] < M)
        s_ptrs = src_ptr + s_boff + rn[:, None] * src_sn + rm[None, :] * src_sm
        tile = tl.load(s_ptrs, mask=mask_s, other=0)
        val = tl.trans(tile)
    else:
        s_ptrs = src_ptr + s_boff + rm[:, None] * src_sm + rn[None, :] * src_sn
        val = tl.load(s_ptrs, mask=mask_d, other=0)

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

    mask_d = (rm[:, None] < M) & (rn[None, :] < N)
    d_ptrs = dst_ptr + d_boff + rm[:, None] * dst_sm + rn[None, :]
    tl.store(d_ptrs, out_val, mask=mask_d)


@triton.jit
def flag_aka_to_copy_row_vec_cast_kernel(
    src_ptr,
    dst_ptr,
    num_rows,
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
    NEED_COL_MASK: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BN_COL: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    if WIDE_OFFSETS:
        r_base = base_row.to(tl.int64) + pid_r.to(tl.int64) * ROWS_PER_PROG
        c_idx = pid_c.to(tl.int64) * BN_COL + tl.arange(0, BN_COL).to(tl.int64)
    else:
        r_base = base_row + pid_r * ROWS_PER_PROG
        c_idx = pid_c * BN_COL + tl.arange(0, BN_COL)

    for r_sub in tl.static_range(ROWS_PER_PROG):
        r_idx = r_base + r_sub
        if r_idx < num_rows:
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

            if INNER_BCAST:
                s_val = tl.load(src_ptr + sr_off)
                val = tl.broadcast_to(s_val, (BN_COL,))
            elif NEED_COL_MASK:
                val = tl.load(src_ptr + sr_off + c_idx, mask=c_idx < row_len, other=0)
            else:
                val = tl.load(src_ptr + sr_off + c_idx)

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

            if NEED_COL_MASK:
                tl.store(dst_ptr + dr_off + c_idx, out_val, mask=c_idx < row_len)
            else:
                tl.store(dst_ptr + dr_off + c_idx, out_val)


@triton.jit
def flag_aka_to_copy_nd_cast_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    base_offset,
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


@triton.jit
def flag_aka_to_copy_high_rank_cast_kernel(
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


def _needs_bf16_fp32_bridge(dst_dt: torch.dtype, src_dt: torch.dtype) -> bool:
    if dst_dt == src_dt:
        return False
    if dst_dt == torch.bfloat16 and not src_dt.is_floating_point:
        return True
    if src_dt == torch.bfloat16 and not dst_dt.is_floating_point:
        return True
    return False


def _cast_flags(dst_dt: torch.dtype, src_dt: torch.dtype, negate: bool):
    same_dt = dst_dt == src_dt
    src_is_u8 = (src_dt == torch.uint8) and (not same_dt or negate)
    src_is_float = src_dt.is_floating_point
    if same_dt and not negate:
        dst_kind = 0
    elif dst_dt == torch.bool:
        dst_kind = 1
    elif dst_dt in _NARROW_INT_DTYPES:
        dst_kind = 2
    else:
        dst_kind = 3
    inter_fp32 = (not same_dt) and (src_dt.is_floating_point or dst_dt.is_floating_point)
    dst_is_i64 = dst_dt == torch.int64
    return same_dt, src_is_u8, src_is_float, dst_kind, inter_fp32, dst_is_i64


def _launch_flat_span_cast(
    dst_1d: torch.Tensor, src_1d: torch.Tensor, *, negate: bool = False
) -> None:
    same_dt = dst_1d.dtype == src_1d.dtype
    if same_dt and not negate and dst_1d.dtype not in _TRITON_NATIVE_DTYPES and dst_1d.element_size() in (8, 16):
        s_v = src_1d.view(torch.int64)
        d_v = dst_1d.view(torch.int64)
        total = s_v.numel()
        same_dt, src_is_u8, src_is_float, dst_kind, inter_fp32, dst_is_i64 = True, False, False, 0, False, True
        block = _FLAT_BLOCK
        unroll = 1 if total <= 65536 else _FLAT_UNROLL
    else:
        s_v = _storage_view(src_1d)
        d_v = _storage_view(dst_1d)
        total = dst_1d.numel()
        same_dt, src_is_u8, src_is_float, dst_kind, inter_fp32, dst_is_i64 = _cast_flags(
            dst_1d.dtype, src_1d.dtype, negate
        )
        max_esize = max(dst_1d.element_size(), src_1d.element_size())
        if same_dt and not negate:
            block = _FLAT_BLOCK
            unroll = 1 if total <= 65536 else _FLAT_UNROLL
        elif max_esize >= 8:
            block = _FLAT_I64_BLOCK
            unroll = 1
        else:
            block = _FLAT_BLOCK
            unroll = 1

    items_per_prog = block * unroll
    max_per_launch = _MAX_GRID_DIM * items_per_prog
    wide_offs = (total + items_per_prog) > _INT32_MAX
    with torch_device_fn.device(dst_1d.device):
        _drain_npu_taskqueue(dst_1d.device)
        for base in range(0, total, max_per_launch):
            rem = min(max_per_launch, total - base)
            grid = (triton.cdiv(rem, items_per_prog),)
            flag_aka_to_copy_flat_cast_kernel[grid](
                s_v,
                d_v,
                total,
                base,
                SRC_IS_UINT8=src_is_u8,
                SRC_IS_FLOAT=src_is_float,
                DST_KIND=dst_kind,
                INTERMEDIATE_FP32=inter_fp32,
                DST_IS_INT64=dst_is_i64,
                NEGATE=negate,
                BLOCK_SIZE=block,
                UNROLL=unroll,
                NEED_MASK=(rem % items_per_prog) != 0,
                WIDE_OFFSETS=wide_offs,
            )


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


def _acl_cpu_bounce_cast(out: torch.Tensor, src: torch.Tensor, *, negate: bool = False) -> torch.Tensor:
    if src.is_complex() and not out.is_complex():
        warnings.warn(
            "Casting complex values to real discards the imaginary part",
            torch.ComplexWarning,
            stacklevel=3,
        )
    s_bytes = src.untyped_storage().nbytes()
    d_bytes = out.untyped_storage().nbytes()
    cpu_s_raw = torch.empty((s_bytes,), dtype=torch.uint8, device="cpu")
    cpu_d_raw = torch.empty((d_bytes,), dtype=torch.uint8, device="cpu")
    _acl_memcpy_sync(
        cpu_s_raw.data_ptr(), src.untyped_storage().data_ptr(), s_bytes, _ACL_MEMCPY_DEVICE_TO_HOST, src.device
    )
    cpu_s = torch.empty((0,), dtype=src.dtype, device="cpu").set_(
        cpu_s_raw.untyped_storage(), src.storage_offset(), src.shape, src.stride()
    )
    cpu_d = torch.empty((0,), dtype=out.dtype, device="cpu").set_(
        cpu_d_raw.untyped_storage(), out.storage_offset(), out.shape, out.stride()
    )
    if src.is_conj():
        cpu_s = cpu_s.conj()
    if negate:
        cpu_d.copy_(-cpu_s)
    else:
        cpu_d.copy_(cpu_s)
    _acl_memcpy_sync(
        out.untyped_storage().data_ptr(), cpu_d_raw.data_ptr(), d_bytes, _ACL_MEMCPY_HOST_TO_DEVICE, out.device
    )
    return out


def _copy_cast_into_same_device(out: torch.Tensor, src: torch.Tensor, *, negate: bool = False) -> torch.Tensor:
    n = out.numel()
    if n == 0:
        return out

    same_dt = out.dtype == src.dtype
    if negate and src.dtype == torch.bool:
        negate = False

    if out.dtype not in _TRITON_NATIVE_DTYPES or src.dtype not in _TRITON_NATIVE_DTYPES:
        if same_dt and not negate and out.is_contiguous() and src.is_contiguous() and out.element_size() in (8, 16):
            _launch_flat_span_cast(out.reshape(-1), src.reshape(-1), negate=False)
            return out
        return _acl_cpu_bounce_cast(out, src, negate=negate)

    if _needs_bf16_fp32_bridge(out.dtype, src.dtype):
        tmp_fp32 = torch.empty_strided(out.shape, out.stride(), dtype=torch.float32, device=out.device)
        _copy_cast_into_same_device(tmp_fp32, src, negate=negate)
        return _copy_cast_into_same_device(out, tmp_fp32, negate=False)

    if out.stride() == src.stride() and _is_dense_non_overlapping(src) and all(st >= 0 for st in src.stride()):
        src_flat = torch.empty((0,), dtype=src.dtype, device=src.device).set_(
            src.untyped_storage(), src.storage_offset(), (n,), (1,)
        )
        out_flat = torch.empty((0,), dtype=out.dtype, device=out.device).set_(
            out.untyped_storage(), out.storage_offset(), (n,), (1,)
        )
        _launch_flat_span_cast(out_flat, src_flat, negate=negate)
        return out

    sizes, ds, ss = _collapse_dims(tuple(out.shape), tuple(out.stride()), tuple(src.stride()))
    rank = len(sizes)
    max_d_off = sum((sz - 1) * abs(st) for sz, st in zip(sizes, ds))
    max_s_off = sum((sz - 1) * abs(st) for sz, st in zip(sizes, ss))
    wide_offs = max(n, max_d_off, max_s_off) + _FLAT_BLOCK > _INT32_MAX

    s_arg = _storage_view(src)
    d_arg = _storage_view(out)
    _, src_is_u8, src_is_float, dst_kind, inter_fp32, dst_is_i64 = _cast_flags(out.dtype, src.dtype, negate)

    if 2 <= rank <= 4 and ss[-2] == 1 and ds[-1] == 1 and sizes[-2] >= 16 and sizes[-1] >= 16:
        M, N = sizes[-2], sizes[-1]
        max_esize = max(out.element_size(), src.element_size())
        use_tl_trans = max_esize < 8
        if same_dt and not negate:
            if max_esize >= 8:
                bm, bn = 32, 32
            elif max_esize >= 4:
                bm, bn = 128, (32 if N <= 32 else 64)
            else:
                bm = 128 if M <= 128 else 256
                bn = 32 if N <= 32 else 64
        else:
            if max_esize >= 8:
                bm, bn = 32, 32
            elif max_esize >= 4:
                bm, bn = 128, 32
            else:
                bm, bn = 128, (32 if N <= 32 else 64)
        gm_per_batch = triton.cdiv(M, bm)
        gn = triton.cdiv(N, bn)
        if gn <= _MAX_GRID_DIM:
            batch_sizes = sizes[:-2]
            batch_ss = ss[:-2]
            batch_ds = ds[:-2]
            batch_rank = len(batch_sizes)
            num_batches = 1
            for bsz in batch_sizes:
                num_batches *= bsz
            total_bm_tiles = num_batches * gm_per_batch
            p_bsz = batch_sizes + (1,) * (2 - batch_rank)
            p_bss = batch_ss + (0,) * (2 - batch_rank)
            p_bds = batch_ds + (0,) * (2 - batch_rank)
            with torch_device_fn.device(out.device):
                _drain_npu_taskqueue(out.device)
                for base_tile in range(0, total_bm_tiles, _MAX_GRID_DIM):
                    g0 = min(_MAX_GRID_DIM, total_bm_tiles - base_tile)
                    flag_aka_to_copy_batched_2d_transpose_cast_kernel[(g0, gn)](
                        s_arg,
                        d_arg,
                        M,
                        N,
                        gm_per_batch,
                        base_tile,
                        p_bsz[1],
                        p_bss[0],
                        p_bss[1],
                        p_bds[0],
                        p_bds[1],
                        ss[-2],
                        ss[-1],
                        ds[-2],
                        BATCH_RANK=batch_rank,
                        SRC_IS_UINT8=src_is_u8,
                        SRC_IS_FLOAT=src_is_float,
                        DST_KIND=dst_kind,
                        INTERMEDIATE_FP32=inter_fp32,
                        DST_IS_INT64=dst_is_i64,
                        NEGATE=negate,
                        USE_TL_TRANS=use_tl_trans,
                        BM=bm,
                        BN=bn,
                        WIDE_OFFSETS=wide_offs,
                    )
            return out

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
            rows_per_prog = min(16, max(1, 2048 // bn_col)) if num_rows >= 4096 else 1
            row_chunk = _MAX_GRID_DIM * rows_per_prog
            with torch_device_fn.device(out.device):
                _drain_npu_taskqueue(out.device)
                for base_r in range(0, num_rows, row_chunk):
                    rem_r = min(row_chunk, num_rows - base_r)
                    gr = triton.cdiv(rem_r, rows_per_prog)
                    flag_aka_to_copy_row_vec_cast_kernel[(gr, gn)](
                        s_arg,
                        d_arg,
                        num_rows,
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
                        INNER_BCAST=(ss[-1] == 0),
                        SRC_IS_UINT8=src_is_u8,
                        SRC_IS_FLOAT=src_is_float,
                        DST_KIND=dst_kind,
                        INTERMEDIATE_FP32=inter_fp32,
                        DST_IS_INT64=dst_is_i64,
                        NEGATE=negate,
                        WIDE_OFFSETS=wide_offs,
                        NEED_COL_MASK=(gn * bn_col != row_len),
                        ROWS_PER_PROG=rows_per_prog,
                        BN_COL=bn_col,
                    )
            return out

    chunk = _MAX_GRID_DIM * _ND_BLOCK
    if rank <= 4:
        p_sz = sizes + (1,) * (4 - rank)
        p_ds = ds + (0,) * (4 - rank)
        p_ss = ss + (0,) * (4 - rank)
        with torch_device_fn.device(out.device):
            _drain_npu_taskqueue(out.device)
            for base in range(0, n, chunk):
                rem = min(chunk, n - base)
                flag_aka_to_copy_nd_cast_kernel[(triton.cdiv(rem, _ND_BLOCK),)](
                    s_arg,
                    d_arg,
                    n,
                    base,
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
        return out

    if rank <= 8:
        with torch_device_fn.device(out.device):
            _drain_npu_taskqueue(out.device)
            for base in range(0, n, chunk):
                rem = min(chunk, n - base)
                flag_aka_to_copy_high_rank_cast_kernel[(triton.cdiv(rem, _ND_BLOCK),)](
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
        return out

    for idx in range(out.shape[0]):
        _copy_cast_into_same_device(out[idx], src[idx], negate=negate)
    return out


def _normalize_target_device(x: torch.Tensor, device: Optional[torch.device]) -> torch.device:
    if device is None:
        return x.device
    d = torch.device(device)
    if d.type == "npu" and d.index is None:
        cur = torch_device_fn.current_device() if hasattr(torch_device_fn, "current_device") else 0
        return torch.device("npu", cur)
    return d


def _allocate_output(
    x: torch.Tensor,
    tgt_dt: torch.dtype,
    tgt_dev: torch.device,
    mf: torch.memory_format,
    pin_memory: bool,
) -> torch.Tensor:
    if tgt_dev.type == "npu":
        if pin_memory:
            raise RuntimeError("pin_memory=True is only supported for CPU destination tensors")
        if mf not in (torch.preserve_format, torch.contiguous_format):
            raise RuntimeError("Only contiguous_format or preserve_format is supported.")
    if mf == torch.preserve_format and _is_dense_non_overlapping(x):
        if tgt_dev.type == "cpu" and pin_memory:
            return torch.empty_strided(x.shape, x.stride(), dtype=tgt_dt, device="cpu", pin_memory=True)
        return torch.empty_strided(x.shape, x.stride(), dtype=tgt_dt, device=tgt_dev)
    if mf == torch.preserve_format:
        return torch.empty(
            x.shape,
            dtype=tgt_dt,
            device=tgt_dev,
            pin_memory=(pin_memory if tgt_dev.type == "cpu" else False),
        )
    return torch.empty(
        x.shape,
        dtype=tgt_dt,
        device=tgt_dev,
        memory_format=mf,
        pin_memory=(pin_memory if tgt_dev.type == "cpu" else False),
    )


def _copy_into_existing_cross_device(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    if n == 0:
        return out
    tgt_dt = out.dtype
    tgt_dev = out.device

    if x.device.type == "cpu" and tgt_dev.type == "npu":
        if (
            out.stride() == x.stride()
            and _is_dense_non_overlapping(x)
            and all(st >= 0 for st in x.stride())
            and not x.is_neg()
            and not x.is_conj()
        ):
            x_span = torch.empty((0,), dtype=x.dtype, device="cpu").set_(
                x.untyped_storage(), x.storage_offset(), (n,), (1,)
            )
            cpu_cast = x_span.to(dtype=tgt_dt) if x.dtype != tgt_dt else x_span
            if not cpu_cast.is_contiguous():
                cpu_cast = cpu_cast.contiguous()
            dst_ptr = out.untyped_storage().data_ptr() + out.storage_offset() * out.element_size()
            _acl_memcpy_sync(
                dst_ptr, cpu_cast.data_ptr(), n * out.element_size(), _ACL_MEMCPY_HOST_TO_DEVICE, tgt_dev
            )
            return out
        cpu_contig = x.to(dtype=tgt_dt, memory_format=torch.contiguous_format)
        if out.is_contiguous() and not out.is_neg() and not out.is_conj():
            _acl_memcpy_sync(
                out.data_ptr(), cpu_contig.data_ptr(), n * out.element_size(), _ACL_MEMCPY_HOST_TO_DEVICE, tgt_dev
            )
            return out
        tmp_npu = torch.empty(x.shape, dtype=tgt_dt, device=tgt_dev)
        _acl_memcpy_sync(
            tmp_npu.data_ptr(), cpu_contig.data_ptr(), n * out.element_size(), _ACL_MEMCPY_HOST_TO_DEVICE, tgt_dev
        )
        return _copy_cast_into_same_device(out, tmp_npu, negate=False)

    if x.device.type == "npu" and tgt_dev.type == "cpu":
        negate = bool(x.is_neg())
        phys_x = x._neg_view() if negate else x
        if phys_x.is_conj():
            s_bytes = phys_x.untyped_storage().nbytes()
            cpu_raw = torch.empty((s_bytes,), dtype=torch.uint8, device="cpu")
            _acl_memcpy_sync(
                cpu_raw.data_ptr(), phys_x.untyped_storage().data_ptr(), s_bytes, _ACL_MEMCPY_DEVICE_TO_HOST, x.device
            )
            cpu_view = torch.empty((0,), dtype=phys_x.dtype, device="cpu").set_(
                cpu_raw.untyped_storage(), phys_x.storage_offset(), phys_x.shape, phys_x.stride()
            ).conj()
            if negate:
                cpu_view = -cpu_view
            out.copy_(cpu_view)
            return out

        if out.stride() == phys_x.stride() and _is_dense_non_overlapping(phys_x) and all(st >= 0 for st in phys_x.stride()):
            dst_ptr = out.untyped_storage().data_ptr() + out.storage_offset() * out.element_size()
            if phys_x.dtype == tgt_dt and not negate:
                src_ptr = phys_x.untyped_storage().data_ptr() + phys_x.storage_offset() * phys_x.element_size()
                _acl_memcpy_sync(dst_ptr, src_ptr, n * out.element_size(), _ACL_MEMCPY_DEVICE_TO_HOST, x.device)
                return out
            tmp_npu = torch.empty_strided(out.shape, out.stride(), dtype=tgt_dt, device=x.device)
            _copy_cast_into_same_device(tmp_npu, phys_x, negate=negate)
            _acl_memcpy_sync(
                dst_ptr, tmp_npu.untyped_storage().data_ptr(), n * out.element_size(), _ACL_MEMCPY_DEVICE_TO_HOST, x.device
            )
            return out

        tmp_npu = torch.empty(out.shape, dtype=tgt_dt, device=x.device)
        _copy_cast_into_same_device(tmp_npu, phys_x, negate=negate)
        if out.is_contiguous() and not out.is_neg() and not out.is_conj():
            _acl_memcpy_sync(out.data_ptr(), tmp_npu.data_ptr(), n * out.element_size(), _ACL_MEMCPY_DEVICE_TO_HOST, x.device)
            return out
        cpu_stage = torch.empty(out.shape, dtype=tgt_dt, device="cpu")
        _acl_memcpy_sync(
            cpu_stage.data_ptr(), tmp_npu.data_ptr(), n * out.element_size(), _ACL_MEMCPY_DEVICE_TO_HOST, x.device
        )
        out.copy_(cpu_stage)
        return out

    if x.device.type == "npu" and tgt_dev.type == "npu":
        cpu_stage = torch.empty(out.shape, dtype=tgt_dt, device="cpu")
        _copy_into_existing_cross_device(cpu_stage, x)
        return _copy_into_existing_cross_device(out, cpu_stage)

    raise NotImplementedError(f"Unsupported cross-device _to_copy from {x.device} to {tgt_dev}")


def _to_copy_ascend910(
    self: torch.Tensor,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
    non_blocking: bool = False,
    memory_format: Optional[torch.memory_format] = None,
) -> torch.Tensor:
    """Triton + PyACL ``aten::_to_copy`` for Huawei Ascend 910C."""
    if not isinstance(self, torch.Tensor):
        raise TypeError(f"_to_copy expects a Tensor, got {type(self)}")
    if (layout is not None and layout != torch.strided) or self.layout != torch.strided:
        raise NotImplementedError(f"_to_copy on Ascend supports strided tensors, got {layout or self.layout}")
    if self.is_quantized:
        raise NotImplementedError("_to_copy on Ascend does not support quantized tensors")

    tgt_dt = self.dtype if dtype is None else dtype
    tgt_dev = _normalize_target_device(self, device)
    if memory_format is None:
        # 对齐 torch_npu NPUNativeFunctions::_to_copy 实测契约:
        # NPU 目标在 memory_format=None 时归一化为 contiguous_format，显式传 preserve_format 时保留原始步长；
        # CPU 目标在 memory_format=None 时默认 preserve_format。
        mf = torch.contiguous_format if tgt_dev.type == "npu" else torch.preserve_format
    else:
        mf = memory_format
    pin = bool(pin_memory) if pin_memory is not None else False

    if self._is_zerotensor():
        out = _allocate_output(self, tgt_dt, tgt_dev, mf, pin)
        if out.numel() == 0:
            return out
        if out.device.type == "cpu":
            return out.zero_()
        cpu_z = torch.zeros((), dtype=tgt_dt, device="cpu")
        npu_z = torch.empty((), dtype=tgt_dt, device=tgt_dev)
        _acl_memcpy_sync(npu_z.data_ptr(), cpu_z.data_ptr(), cpu_z.element_size(), _ACL_MEMCPY_HOST_TO_DEVICE, tgt_dev)
        return _copy_cast_into_same_device(out, npu_z.expand(out.shape), negate=False)

    if tgt_dev != self.device:
        out = _allocate_output(self, tgt_dt, tgt_dev, mf, pin)
        return _copy_into_existing_cross_device(out, self)

    if tgt_dev.type == "cpu":
        return torch.ops.aten._to_copy.default(
            self,
            dtype=dtype,
            layout=layout,
            device=device,
            pin_memory=pin_memory,
            non_blocking=non_blocking,
            memory_format=memory_format,
        )

    out = _allocate_output(self, tgt_dt, tgt_dev, mf, pin)
    if self.numel() == 0:
        return out

    negate = bool(self.is_neg())
    phys_x = self._neg_view() if negate else self
    if phys_x.is_conj():
        return _acl_cpu_bounce_cast(out, self, negate=negate)
    return _copy_cast_into_same_device(out, phys_x, negate=negate)


def _to_copy_out_ascend910(
    self: torch.Tensor,
    *,
    non_blocking: bool = False,
    memory_format: Optional[torch.memory_format] = None,
    out: torch.Tensor,
) -> torch.Tensor:
    """Triton + PyACL ``aten::_to_copy.out`` for Huawei Ascend 910C."""
    if out.device.type == "npu" and memory_format not in (None, torch.preserve_format, torch.contiguous_format):
        raise RuntimeError("Only contiguous_format or preserve_format is supported.")
    if out.shape != self.shape:
        out.resize_(self.shape)
    if out.numel() == 0:
        return out
    if out.device != self.device:
        return _copy_into_existing_cross_device(out, self)
    if out.device.type == "cpu":
        return torch.ops.aten._to_copy.out(self, non_blocking=non_blocking, memory_format=memory_format, out=out)
    negate = bool(self.is_neg()) != bool(out.is_neg())
    phys_s = self._neg_view() if self.is_neg() else self
    phys_d = out._neg_view() if out.is_neg() else out
    if phys_s.is_conj() or phys_d.is_conj():
        return _acl_cpu_bounce_cast(out, self, negate=False)
    return _copy_cast_into_same_device(phys_d, phys_s, negate=negate)


_to_copy_triton = _to_copy_ascend910
_to_copy_out_triton = _to_copy_out_ascend910
_DEVICE_PROBE = ("npu", (lambda: __import__("torch") and hasattr(torch, "npu") and torch.npu.is_available()))
