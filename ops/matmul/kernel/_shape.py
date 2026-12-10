"""Shared torch.matmul shape handling for the reference and device paths."""
from __future__ import annotations

import torch


def matrix_inputs(a: torch.Tensor, b: torch.Tensor):
    if a.ndim == 0 or b.ndim == 0:
        raise RuntimeError("matmul requires both arguments to be at least 1-D")
    a_vector, b_vector = a.ndim == 1, b.ndim == 1
    left = a.unsqueeze(0) if a_vector else a
    right = b.unsqueeze(-1) if b_vector else b
    if left.shape[-1] != right.shape[-2]:
        raise RuntimeError(
            f"matmul contraction dimensions differ: {left.shape[-1]} "
            f"and {right.shape[-2]}"
        )
    batch_shape = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
    left = left.expand(batch_shape + left.shape[-2:])
    right = right.expand(batch_shape + right.shape[-2:])
    return left, right, batch_shape, a_vector, b_vector


def restore_output(out: torch.Tensor, a_vector: bool, b_vector: bool):
    if a_vector:
        out = out.squeeze(-2)
    if b_vector:
        out = out.squeeze(-1)
    return out


def matmul_backward(a: torch.Tensor, b: torch.Tensor,
                    grad_output: torch.Tensor, matmul,
                    need_a: bool = True, need_b: bool = True):
    """Apply the same broadcast and vector gradient rules to either backend."""
    a_vector, b_vector = a.ndim == 1, b.ndim == 1
    left = a.unsqueeze(0) if a_vector else a
    right = b.unsqueeze(-1) if b_vector else b
    grad = grad_output
    # Broadcast reduction and sum() can produce zero-stride gradients. Biren's
    # JIT path rejects that layout; materializing it preserves the same values.
    if not grad.is_contiguous():
        grad = grad.contiguous()
    if b_vector:
        grad = grad.unsqueeze(-1)
    if a_vector:
        grad = grad.unsqueeze(-2)

    grad_a = grad_b = None
    if need_a:
        grad_a = matmul(grad, right.transpose(-2, -1))
        grad_a = grad_a.sum_to_size(*left.shape)
        if a_vector:
            grad_a = grad_a.squeeze(-2)
    if need_b:
        grad_b = matmul(left.transpose(-2, -1), grad)
        grad_b = grad_b.sum_to_size(*right.shape)
        if b_vector:
            grad_b = grad_b.squeeze(-1)
    return grad_a, grad_b


def _should_fold(tensor1: torch.Tensor, tensor2: torch.Tensor) -> bool:
    """ATen LinearAlgebra::should_fold 复刻（无 out= 口径——本 route 不
    实现 out 变体, 对应原生 ``!has_out`` 分支）。"""
    tensor1_larger = tensor1.dim() >= tensor2.dim()
    t1 = tensor1 if tensor1_larger else tensor2.transpose(-1, -2)
    dim_t1 = t1.dim()
    dim_t2 = tensor2.dim() if tensor1_larger else tensor1.dim()
    if not (dim_t1 >= 3 and dim_t2 <= 2):
        return False
    t2_requires_grad = (tensor2.requires_grad if tensor1_larger
                        else tensor1.requires_grad)
    if t2_requires_grad:
        # 原生: 梯度内存优化（避免 backward 实例化 b*n*k 张量）
        return True
    if tensor1.dim() == 2:
        return False
    if t1.numel() == 0:
        return True
    shape = t1.shape
    strides = t1.stride()
    for i in range(dim_t1 - 2):
        if strides[i] != strides[i + 1] * shape[i + 1]:
            return False
    return True


def _matmul_route(tensor1: torch.Tensor,
                  tensor2: torch.Tensor) -> torch.Tensor:
    """ATen LinearAlgebra::_matmul_impl 内核分派复刻（纯函数, 无设备
    校验——CPU 单测逐位对拍 torch.matmul; 真机逐位一致由「同 kernel 同
    形态」保证, thead-ppu-c2 实证见 matmul PLATFORM.md）。

    分派表（与原生逐条对应）:
      1D×1D→dot · 2D×1D→mv · 1D×2D→unsqueeze(0).mm().squeeze_(0)
      2D×2D→mm · ND×(1D|2D) 且可折叠→reshape+mm/mv（should_fold）
      其余（≥3D 广播）→ expand+reshape+bmm
    """
    d1, d2 = tensor1.dim(), tensor2.dim()
    if d1 == 0 or d2 == 0:
        raise RuntimeError(
            "both arguments to matmul need to be at least 1D, but they are "
            f"{d1}D and {d2}D")
    if d1 == 1 and d2 == 1:
        return torch.dot(tensor1, tensor2)
    if d1 == 2 and d2 == 1:
        return torch.mv(tensor1, tensor2)
    if d1 == 1 and d2 == 2:
        return tensor1.unsqueeze(0).mm(tensor2).squeeze_(0)
    if d1 == 2 and d2 == 2:
        return torch.mm(tensor1, tensor2)
    if _should_fold(tensor1, tensor2):
        transpose = d2 > d1
        t1 = tensor2.transpose(-1, -2) if transpose else tensor1
        t2 = tensor2 if not transpose else (
            tensor1.t() if d1 == 2 else tensor1)
        output_shape = list(t1.shape[:-1])
        folded_dim1 = 1
        for s in output_shape:
            folded_dim1 *= s
        t2_is_matrix = t2.dim() == 2
        if t2_is_matrix:
            output_shape.append(t2.shape[1])
        t1_folded = t1.reshape(folded_dim1, t1.shape[-1])
        if t2_is_matrix:
            output = t1_folded.mm(t2).view(output_shape)
            # 原生 mT 语义（末两维转置, 3D 输出安全——.t() 只接受 ≤2D,
            # 评审 2026-11-30 回归 (3,4)@(2,4,5) 双侧梯度折叠向实证）
            return output.transpose(-1, -2).contiguous() if transpose \
                else output
        return t1_folded.mv(t2).view(output_shape)
    n = tensor1.shape[-2] if d1 > 1 else 1
    m1 = tensor1.shape[-1]
    batch1 = list(tensor1.shape[:max(d1 - 2, 0)])
    m2 = tensor2.shape[-2] if d2 > 1 else tensor2.shape[0]
    p = tensor2.shape[-1] if d2 > 1 else 1
    batch2 = list(tensor2.shape[:max(d2 - 2, 0)])
    output_shape = list(torch.broadcast_shapes(batch1, batch2))
    expand_batch = 1
    for s in output_shape:
        expand_batch *= s
    t1_expanded = tensor1.expand(output_shape + [n, m1]) \
        .reshape(expand_batch, n, m1)
    vector_rhs = d2 == 1
    if vector_rhs:
        t2_expanded = tensor2.expand(output_shape + [m2]) \
            .reshape(expand_batch, m2).unsqueeze(2)
    else:
        t2_expanded = tensor2.expand(output_shape + [m2, p]) \
            .reshape(expand_batch, m2, p)
    out_shape = list(output_shape)
    if d1 > 1:
        out_shape.append(n)
    if d2 > 1:
        out_shape.append(p)
    if vector_rhs:
        return t1_expanded.bmm(t2_expanded).squeeze(-1).view(out_shape)
    return t1_expanded.bmm(t2_expanded).view(out_shape)
