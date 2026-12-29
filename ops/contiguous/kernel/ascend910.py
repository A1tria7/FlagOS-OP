# Triton 级实现: aten::contiguous 的华为昇腾 Ascend 910C (ascend910) 版本（FlagAKA 生成并真机审计晋升）。
#
# 核心设计（适配 Ascend 910C / Atlas A3, Ascend910_93xx, 192 KB UB/AIV, ~1.6 TB/s 双 Die HBM）:
#   1. 别名零拷贝快路径: 已满足 contiguous_format 且无虚负号/共轭视图标记时直接返回 self 本身。
#   2. 零动态 range 循环 + tl.static_range 编译期展开 + Host 按 coreDim <= 65535 分块启动
#      （规避 FlagTree 3.5.1 shmem 编译缺陷与驱动 uint16 grid 上限）。
#   3. 批量化 2D 单位步长转置分块核（覆盖 2D .t()、4D NCHW<->NHWC .permute(0,2,3,1) 与 3D/4D MHA .transpose(1,2)，
#      Scalar-Unit 标量计算 batch 偏移 0 B 向量 UB 占用 + <=2B 64x64 / >=4B 32x64 MTE 突发分块）。
#   4. Scalar-Unit 外维行寻址 + 尾轴 1D MTE 连续采集/广播核（UB 仅 4~8 KB）+ 1D-8D 任意步长 gather 核。
#   5. 全 dtype 支持（fp16/bf16/fp32/bool/uint8/int8/int16/int32/int64；uint8/bool 经 .view(int8) 重解释，
#      float64/complex* 经 CANN PyACL 兜底）+ OpCommand 队列 FIFO 排空同步。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C (ascend910) Triton 实现（FlagAKA 生成）
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

import importlib.util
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
def flag_aka_contig_flat_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    base_offset,
    SRC_BCAST: tl.constexpr,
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
        if SRC_BCAST:
            s_val = tl.load(src_ptr)
            val = tl.broadcast_to(s_val, (BLOCK_SIZE,))
            if NEGATE:
                val = -val
            if NEED_MASK:
                tl.store(dst_ptr + offs, val, mask=offs < n_elements)
            else:
                tl.store(dst_ptr + offs, val)
        else:
            if NEED_MASK:
                mask = offs < n_elements
                val = tl.load(src_ptr + offs, mask=mask)
                if NEGATE:
                    val = -val
                tl.store(dst_ptr + offs, val, mask=mask)
            else:
                val = tl.load(src_ptr + offs)
                if NEGATE:
                    val = -val
                tl.store(dst_ptr + offs, val)


@triton.jit
def flag_aka_contig_batched_2d_transpose_kernel(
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
    if NEGATE:
        val = -val
    tl.store(d_ptrs, val, mask=mask_d)


@triton.jit
def flag_aka_contig_row_vec_kernel(
    src_ptr,
    dst_ptr,
    num_rows,
    row_len,
    base_row,
    d1,
    d2,
    ss0,
    ss1,
    ss2,
    OUTER_RANK: tl.constexpr,
    INNER_BCAST: tl.constexpr,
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
            elif OUTER_RANK == 2:
                i1 = r_idx % d1
                i0 = r_idx // d1
                sr_off = i0 * ss0 + i1 * ss1
            else:
                i2 = r_idx % d2
                t = r_idx // d2
                i1 = t % d1
                i0 = t // d1
                sr_off = i0 * ss0 + i1 * ss1 + i2 * ss2

            dr_off = r_idx * row_len
            if INNER_BCAST:
                s_val = tl.load(src_ptr + sr_off)
                val = tl.broadcast_to(s_val, (BN_COL,))
            elif NEED_COL_MASK:
                val = tl.load(src_ptr + sr_off + c_idx, mask=c_idx < row_len, other=0)
            else:
                val = tl.load(src_ptr + sr_off + c_idx)
            if NEGATE:
                val = -val
            if NEED_COL_MASK:
                tl.store(dst_ptr + dr_off + c_idx, val, mask=c_idx < row_len)
            else:
                tl.store(dst_ptr + dr_off + c_idx, val)


@triton.jit
def flag_aka_contig_nd_gather_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    base_offset,
    d1,
    d2,
    d3,
    ss0,
    ss1,
    ss2,
    ss3,
    RANK: tl.constexpr,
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
    elif RANK == 2:
        c1 = lin % d1
        c0 = lin // d1
        s_off = c0 * ss0 + c1 * ss1
    elif RANK == 3:
        c2 = lin % d2
        t = lin // d2
        c1 = t % d1
        c0 = t // d1
        s_off = c0 * ss0 + c1 * ss1 + c2 * ss2
    else:
        c3 = lin % d3
        t = lin // d3
        c2 = t % d2
        t = t // d2
        c1 = t % d1
        c0 = t // d1
        s_off = c0 * ss0 + c1 * ss1 + c2 * ss2 + c3 * ss3
    val = tl.load(src_ptr + s_off, mask=mask)
    if NEGATE:
        val = -val
    tl.store(dst_ptr + lin, val, mask=mask)


@triton.jit
def flag_aka_contig_high_rank_gather_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    base_offset,
    SHAPE: tl.constexpr,
    SRC_STRIDES: tl.constexpr,
    NEGATE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    lin = base_offset.to(tl.int64) + tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = lin < n_elements
    rem = lin
    s_off = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = rem % SHAPE[axis]
        rem = rem // SHAPE[axis]
        s_off += coord * SRC_STRIDES[axis]
    val = tl.load(src_ptr + s_off, mask=mask)
    if NEGATE:
        val = -val
    tl.store(dst_ptr + lin, val, mask=mask)


def _storage_view(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.uint8, torch.bool):
        return t.view(torch.int8)
    return t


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


def _acl_cpu_contig_fallback(inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    s_bytes = inp.untyped_storage().nbytes()
    cpu_s_raw = torch.empty((s_bytes,), dtype=torch.uint8, device="cpu")
    _acl_memcpy_sync(
        cpu_s_raw.data_ptr(), inp.untyped_storage().data_ptr(), s_bytes, _ACL_MEMCPY_DEVICE_TO_HOST, inp.device
    )
    cpu_s = torch.empty((0,), dtype=inp.dtype, device="cpu").set_(
        cpu_s_raw.untyped_storage(), inp.storage_offset(), inp.shape, inp.stride()
    )
    if inp.is_conj():
        cpu_s = cpu_s.conj()
    if inp.is_neg():
        cpu_s = -cpu_s
    cpu_out = cpu_s.contiguous()
    d_bytes = cpu_out.numel() * cpu_out.element_size()
    _acl_memcpy_sync(out.data_ptr(), cpu_out.data_ptr(), d_bytes, _ACL_MEMCPY_HOST_TO_DEVICE, out.device)
    return out


def _materialize_into_contiguous(out: torch.Tensor, inp: torch.Tensor, *, negate: bool) -> torch.Tensor:
    n = out.numel()
    if n == 0:
        return out
    if inp.dtype not in _TRITON_NATIVE_DTYPES or inp.is_conj():
        return _acl_cpu_contig_fallback(inp, out)

    sizes, ds, ss = _collapse_dims(tuple(inp.shape), tuple(out.stride()), tuple(inp.stride()))
    rank = len(sizes)
    max_s_off = sum((sz - 1) * abs(st) for sz, st in zip(sizes, ss))
    wide_offs = max(n, max_s_off) + _FLAT_BLOCK * _FLAT_UNROLL > _INT32_MAX

    s_arg = _storage_view(inp)
    d_arg = _storage_view(out)
    if negate and inp.dtype == torch.bool:
        negate = False

    if rank == 1 and ss[0] in (0, 1):
        unroll = 1 if n <= 65536 else _FLAT_UNROLL
        items = _FLAT_BLOCK * unroll
        max_per_launch = _MAX_GRID_DIM * items
        with torch_device_fn.device(inp.device):
            _drain_npu_taskqueue(inp.device)
            for base in range(0, n, max_per_launch):
                rem = min(max_per_launch, n - base)
                grid = (triton.cdiv(rem, items),)
                flag_aka_contig_flat_kernel[grid](
                    s_arg,
                    d_arg,
                    n,
                    base,
                    SRC_BCAST=(ss[0] == 0),
                    NEGATE=negate,
                    BLOCK_SIZE=_FLAT_BLOCK,
                    UNROLL=unroll,
                    NEED_MASK=(rem % items) != 0,
                    WIDE_OFFSETS=wide_offs,
                )
        return out

    if 2 <= rank <= 4 and ss[-2] == 1 and ds[-1] == 1 and sizes[-2] >= 16 and sizes[-1] >= 16:
        M, N = sizes[-2], sizes[-1]
        esize = out.element_size()
        use_tl_trans = esize < 8
        if esize >= 8:
            bm, bn = 32, 32
        elif esize >= 4:
            bm, bn = 128, (32 if N <= 32 else 64)
        else:
            bm = 128 if M <= 128 else 256
            bn = 32 if N <= 32 else 64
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
            with torch_device_fn.device(inp.device):
                _drain_npu_taskqueue(inp.device)
                for base_tile in range(0, total_bm_tiles, _MAX_GRID_DIM):
                    g0 = min(_MAX_GRID_DIM, total_bm_tiles - base_tile)
                    flag_aka_contig_batched_2d_transpose_kernel[(g0, gn)](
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
            outer_ss = ss[:-1]
            outer_rank = len(outer_sizes)
            num_rows = 1
            for sz in outer_sizes:
                num_rows *= sz
            p_osz = outer_sizes + (1,) * (3 - outer_rank)
            p_oss = outer_ss + (0,) * (3 - outer_rank)
            rows_per_prog = min(16, max(1, 2048 // bn_col)) if num_rows >= 4096 else 1
            row_chunk = _MAX_GRID_DIM * rows_per_prog
            with torch_device_fn.device(inp.device):
                _drain_npu_taskqueue(inp.device)
                for base_r in range(0, num_rows, row_chunk):
                    rem_r = min(row_chunk, num_rows - base_r)
                    gr = triton.cdiv(rem_r, rows_per_prog)
                    flag_aka_contig_row_vec_kernel[(gr, gn)](
                        s_arg,
                        d_arg,
                        num_rows,
                        row_len,
                        base_r,
                        p_osz[1],
                        p_osz[2],
                        p_oss[0],
                        p_oss[1],
                        p_oss[2],
                        OUTER_RANK=outer_rank,
                        INNER_BCAST=(ss[-1] == 0),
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
        p_ss = ss + (0,) * (4 - rank)
        with torch_device_fn.device(inp.device):
            _drain_npu_taskqueue(inp.device)
            for base in range(0, n, chunk):
                rem = min(chunk, n - base)
                flag_aka_contig_nd_gather_kernel[(triton.cdiv(rem, _ND_BLOCK),)](
                    s_arg,
                    d_arg,
                    n,
                    base,
                    p_sz[1],
                    p_sz[2],
                    p_sz[3],
                    p_ss[0],
                    p_ss[1],
                    p_ss[2],
                    p_ss[3],
                    RANK=rank,
                    NEGATE=negate,
                    WIDE_OFFSETS=wide_offs,
                    BLOCK_SIZE=_ND_BLOCK,
                )
        return out

    if rank <= 8:
        with torch_device_fn.device(inp.device):
            _drain_npu_taskqueue(inp.device)
            for base in range(0, n, chunk):
                rem = min(chunk, n - base)
                flag_aka_contig_high_rank_gather_kernel[(triton.cdiv(rem, _ND_BLOCK),)](
                    s_arg,
                    d_arg,
                    n,
                    base,
                    SHAPE=sizes,
                    SRC_STRIDES=ss,
                    NEGATE=negate,
                    BLOCK_SIZE=_ND_BLOCK,
                )
        return out

    for idx in range(out.shape[0]):
        _materialize_into_contiguous(out[idx], inp[idx], negate=negate)
    return out


def contiguous_ascend910(
    inp: torch.Tensor, memory_format: Optional[torch.memory_format] = torch.contiguous_format
) -> torch.Tensor:
    """Triton-backed ``aten::contiguous`` for Huawei Ascend 910C."""
    if not isinstance(inp, torch.Tensor):
        raise TypeError("contiguous() expects a Tensor, got ", type(inp))
    if memory_format is None:
        memory_format = torch.contiguous_format
    if memory_format == torch.preserve_format:
        raise RuntimeError("preserve memory format is unsupported by the contiguous operator")
    if memory_format != torch.contiguous_format:
        raise RuntimeError("NPU contiguous operator only supported contiguous memory format.")

    if inp.layout != torch.strided:
        raise NotImplementedError(f"contiguous on Ascend supports strided tensors, got {inp.layout}")
    if inp.is_quantized:
        raise NotImplementedError("contiguous on Ascend does not support quantized tensors")

    if inp._is_zerotensor():
        return torch.zeros(inp.shape, dtype=inp.dtype, device=inp.device)

    if inp.is_contiguous(memory_format=memory_format) and not inp.is_neg() and not inp.is_conj():
        return inp

    if inp.device.type == "cpu":
        return inp.contiguous(memory_format=memory_format)

    out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device, memory_format=memory_format)
    if inp.numel() == 0:
        return out

    negate = bool(inp.is_neg())
    phys_inp = inp._neg_view() if negate else inp
    if phys_inp.is_conj():
        return _acl_cpu_contig_fallback(inp, out)
    return _materialize_into_contiguous(out, phys_inp, negate=negate)


contiguous_triton = contiguous_ascend910
_DEVICE_PROBE = ("npu", (lambda: __import__("torch") and hasattr(torch, "npu") and torch.npu.is_available()))
