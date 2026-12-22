# 注册: 路线 A1（torch 算子替换 · aten 宿主）。
#
# linear 是标准 aten 算子，宿主决定交付路径 = A1（本库集成指南）。
# thead-ppu 注册 key = **基键 CUDA**（中央 configs/devices/thead-ppu.yaml
# 同款分层设计, scripts/smoke_dispatch_key.py 实测基键 grad/no_grad/
# inference_mode 三口径全拦截且反向梯度对齐原生公式）: 委托型算子注册在
# autograd 节点之下——原生 backward 保留（无需 autograd.Function）、
# inference_mode 亦拦截; AutogradCUDA 仅适用于自带反向的算子（如 gelu
# 的 _GeluFn）。PPU 经 CUDA 兼容层直曝 device.type="cuda"。
#
# autograd: 委托原生 aten::linear——原生 autograd 节点随 redispatch 的
# CompositeExplicitAutograd 语义自动建立（linear 的导数公式引用原生
# matmul/mm/add 组合, 不经本注册）, 无需自建 autograd.Function
# （type_as 同款直注册; gelu 需自带反向是因为其注册函数为自研 Triton）。
#
# 调用计数（内存 + 可选文件落地）: 框架级测试跨进程读取, pid 分片避免
# TP 多 worker 并发写竞争（docs/testing.md「pid 分片」）。
from __future__ import annotations

import importlib.util
import json
import os

import torch

CALL_COUNT = {"linear": 0}
_COUNT_BASE = os.environ.get("A1_LINEAR_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None
_KERNEL = None          # 注册时绑定的平台 backend 模块（中性 API）
_PLATFORM = None


def _kernel():
    """当前平台 backend 模块（Ascend 注册时绑定; 未绑定回落 thead）。"""
    if _KERNEL is not None:
        return _KERNEL
    try:
        from .kernel import thead_ppu as _m
    except ImportError:
        from kernel import thead_ppu as _m
    return _m


def _kfn(name):
    """中性函数名 → backend 函数（thead 保留 *_ppu 历史命名;
    p800 直调为 *_p800_direct, issue #64）。"""
    mod = _kernel()
    candidates = [name, f"{name}_ppu"]
    if "_direct" in name:
        candidates.append(name.replace("_direct", "_ppu_direct", 1))
        candidates.append(name.replace("_direct", "_p800_direct", 1))
    for candidate in candidates:
        fn = getattr(mod, candidate, None)
        if fn is not None:
            return fn
    raise AttributeError(f"{mod.__name__} 未提供 {candidates}")


try:  # 包态: ops.linear.kernel.*
    from .kernel import ascend910 as _ascend
    from .kernel import biren as _biren
    from .kernel import mlu590 as _mlu590
    from .kernel import p800_kunlunxin as _p800
    from .kernel import thead_ppu as _thead
except ImportError:  # 脚本态: OP_DIR 在 sys.path（injection 同款）
    from kernel import ascend910 as _ascend
    from kernel import biren as _biren
    from kernel import mlu590 as _mlu590
    from kernel import p800_kunlunxin as _p800
    from kernel import thead_ppu as _thead


def _bump() -> None:
    CALL_COUNT["linear"] = CALL_COUNT.get("linear", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["linear"] = counts.get("linear", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


# ── 平台选择（thead-ppu 首平台 + ascend910 + p800-kunlunxin, #72/#64）──
_BACKENDS = {
    "thead-ppu": _thead,
    "ascend910": _ascend,
    "p800-kunlunxin": _p800,
    "mlu590": _mlu590,
    "cambricon": _mlu590,
    "mlu-baseline": _mlu590,
    "biren": _biren,
    "biren166m": _biren,
    "biren-c2-vllm": _biren,
}

# AutogradCUDA/CUDA 双候选（XMLIR 伪装 CUDA / PPU CUDA 兼容层）进程级缓存——
# 栈身份进程内不变（T1 教训: 无缓存的 find_spec 路由 80-100µs/调用）。
_CUDA_IMPL = None


def _cuda_backend():
    global _CUDA_IMPL
    if _CUDA_IMPL is not None:
        return _CUDA_IMPL
    if importlib.util.find_spec("torch_xmlir") is not None:
        try:
            import torch_xmlir  # noqa: F401

            _CUDA_IMPL = _p800
            return _CUDA_IMPL
        except Exception:
            pass
    if _thead._has_ppu_stack():
        _CUDA_IMPL = _thead
        return _CUDA_IMPL
    raise RuntimeError(
        "AutogradCUDA/CUDA 需要 torch_xmlir（P800）或 PPU 栈（thead），"
        "当前环境两者皆无（或显式传 platform=）")


def _privateuse_backend():
    if importlib.util.find_spec("torch_mlu") is not None:
        return _mlu590
    if importlib.util.find_spec("torch_br") is not None:
        return _biren
    return _ascend


def _backend_for(dispatch_key: str | None, platform=None):
    if platform is not None:
        if platform not in _BACKENDS:
            raise RuntimeError(
                f"未知 platform={platform!r}; 已支持: {list(_BACKENDS)}"
                "（新平台接入见 ops/sdpa/PLATFORM.md §5 范式）")
        return _BACKENDS[platform]
    if dispatch_key in ("AutogradCUDA", "CUDA"):
        return _cuda_backend()
    if dispatch_key in ("AutogradPrivateUse1", "PrivateUse1"):
        return _privateuse_backend()
    raise RuntimeError(
        f"未知 dispatch_key={dispatch_key!r}; 已支持: AutogradCUDA/CUDA/"
        "AutogradPrivateUse1/PrivateUse1（或显式传 platform）")


def _probe_ok(backend) -> bool:
    if backend is _ascend:
        return _ascend._has_ascend_stack()
    if backend is _mlu590:
        return _mlu590._has_mlu_stack()
    if backend is _biren:
        return _biren._has_biren_stack()
    if not torch.cuda.is_available():
        return False
    if backend is _p800:
        return _p800._has_kunlunxin_stack()
    try:
        return any(
            "PPU" in torch.cuda.get_device_name(i)
            for i in range(torch.cuda.device_count())
        )
    except Exception:
        return False


class _LinearFn(torch.autograd.Function):
    """原生 forward（CUDA redispatch 下探厂商 addmm/mm）+ 组合反向。

    反向用 aten::matmul / sum 组合（不同算子名, 与本注册无递归;
    同进程若亦注册 ops.matmul, 则组合自然路由到 matmul 交付——族行为）。
    linear 的 ATen 导数公式即 matmul/sum 组合（ND 输入先 reshape 2D）。
    1D weight 按矩阵形状 (1,K) 参与，仅在返回前还原其原始形状。
    """

    @staticmethod
    def forward(ctx, input, weight, bias):
        ctx.save_for_backward(input, weight)
        ctx.has_bias = bias is not None
        return _kfn("linear")(input, weight, bias)

    @staticmethod
    def backward(ctx, grad_out):
        input, weight = ctx.saved_tensors
        with torch.no_grad():
            grad_input, grad_weight, grad_bias = _linear_backward(
                grad_out, input, weight,
                ctx.needs_input_grad[:3], ctx.has_bias)
        return grad_input, grad_weight, grad_bias


def linear_aten(input, weight, bias=None):
    """aten::linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor"""
    _bump()
    if torch.is_grad_enabled() and isinstance(input, torch.Tensor) \
            and (input.requires_grad or weight.requires_grad
                 or (bias is not None and bias.requires_grad)):
        return _LinearFn.apply(input, weight, bias)
    return _kfn("linear")(input, weight, bias)


def linear_direct_aten(input, weight, bias=None):
    """CUDA **基键**直调 impl（C2 注入专用, 与生产 AutogradCUDA impl 的
    区别见 kernel.linear_ppu_direct docstring——基键注册后同名 redispatch
    会重入自身, 必须走原生分解直调）。

    边界（thead-ppu-c2 实证登记）: 基键注册会覆盖该栈挂在 CUDA 键上的
    autocast 粘合（autocast_mode.cpp 同键覆盖告警）→ autograd 断链——
    故基键口径仅用于 C2 注入子进程（推理消费）, 生产注册仍 AutogradCUDA
    （embedding C2 同款双口径, A1_DISPATCH_KEY=CUDA 先例）。

    A1_LINEAR_SELFCHECK=1: 逐调用双算（直调 vs CompositeImplicitAutograd
    原生组合 redispatch——linear 原生无独立 CUDA kernel, 组合即原生）,
    max|diff| 落 JSONL（C2 数值自检取证）。
    """
    _bump()
    got = _kfn("linear_direct")(input, weight, bias)
    if os.environ.get("A1_LINEAR_SELFCHECK") == "1":
        try:
            keyset = torch._C.DispatchKeySet(
                torch._C.DispatchKey.CompositeExplicitAutograd)
            ref = torch.ops.aten.linear.default.redispatch(
                keyset, input, weight, bias)
            diff = float((got.float() - ref.float()).abs().max())
            rec = {"shape": list(input.shape), "wshape": list(weight.shape),
                   "dtype": str(input.dtype), "bias": bias is not None,
                   "contig": input.is_contiguous(), "max_abs_diff": diff}
            path = os.environ.get("A1_LINEAR_SELFCHECK_FILE")
            if path:
                with open(f"{path}.{os.getpid()}", "a") as f:
                    f.write(json.dumps(rec) + "\n")
        except Exception as e:
            pass
    return got


def _linear_backward(grad_out, input, weight, needs_input_grad, has_bias):
    """linear 导数组合（1D 输入/1D weight 均保持原语义）。

    折叠行数 = **输入前导维乘积**（与 forward 同一行数——评审
    2026-11-30 第二轮第 1 点: 零输出特征 weight (0,4) 时
    ``grad_out.numel() // N`` 除零; 前导维乘积对 K=0/N=0 均无歧义,
    与 PyTorch 2.11 Linear.cpp 展平一致）。原生梯度形状:
    dInput=input.shape、dWeight=weight.shape、dBias=(N,)。
    """
    backend_backward = getattr(_kernel(), "linear_backward", None)
    supported_devices = getattr(_kernel(), "SUPPORTED_DEVICE_TYPES", ())
    if backend_backward is not None and grad_out.device.type in supported_devices:
        return backend_backward(
            grad_out, input, weight, needs_input_grad, has_bias
        )
    matrix_weight = weight.reshape(1, -1) if weight.dim() == 1 else weight
    rows = 1
    for s in input.shape[:-1]:
        rows *= s
    in2d = input.reshape(rows, input.shape[-1])
    raw_out_shape = (rows, matrix_weight.shape[0])
    g2d = grad_out.reshape(raw_out_shape)
    grad_input = grad_weight = grad_bias = None
    if needs_input_grad[0]:
        grad_input = (g2d @ matrix_weight).reshape(input.shape)
    if needs_input_grad[1]:
        grad_weight = g2d.t() @ in2d
        if weight.dim() == 1:
            grad_weight = grad_weight.reshape(weight.shape)
    if has_bias and needs_input_grad[2]:
        grad_bias = g2d.sum(0)
    return grad_input, grad_weight, grad_bias


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 linear 到 aten；Library 对象必须保持引用（否则被回收）。

    dispatch_key: 默认 AutogradCUDA（thead 范式, 自带反向——理由与
    递归/autocast 实证同 ops/native_layer_norm/register.py 文件头）。
    counter: 可选 dict, 命中计数写入 counter["n"]（op 层拦截验证）。
    platform: 显式平台名（多平台时优先于 dispatch_key 推断）。
    """
    global _LIB, _KERNEL, _PLATFORM
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={getattr(backend, '__name__', backend)!r}, "
            f"dispatch_key={dispatch_key!r} 需要可用的目标设备")
    _KERNEL, _PLATFORM = backend, backend.PLATFORM
    # 基键 CUDA → 直调 impl（C2 注入口径; 其余键 → 生产 impl）
    base_fn = linear_direct_aten if dispatch_key == "CUDA" else linear_aten
    fn = base_fn
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return base_fn(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    if backend is _ascend or backend is _mlu590 or backend is _biren:
        # PrivateUse1 后端的双键：AutogradPrivateUse1 覆盖 grad/no_grad，
        # PrivateUse1 覆盖 inference_mode。
        for key in ("AutogradPrivateUse1", "PrivateUse1"):
            _LIB.impl("linear", fn, key)
    else:
        _LIB.impl("linear", fn, dispatch_key)
    return _LIB


# 统一入口别名（与 A2/B 插件约定对齐，便于框架级注入）
register = register_a1
