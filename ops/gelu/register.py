# 注册: 路线 A1（torch 算子替换 · aten 宿主）。
#
# gelu 是标准 aten 算子，宿主决定交付路径 = A1（本库集成指南）。
# thead-ppu 算子本地注册 key = **AutogradCUDA**（ops/sdpa/PLATFORM.md §3c
# 先例: 探针 6/7 命中, 唯一零命中是 inference_mode——known-issues #19.3
# 通病, 如实登记为平台边界; 中央 YAML 基键 CUDA 有意分层, 见该文件
# §3c-1）。PPU 经 CUDA 兼容层直曝 device.type="cuda"。
# p800-kunlunxin（issue #64, PR #68）同为 AutogradCUDA: backend =
# kernel/p800_kunlunxin.py 双实现路由入口（GELU_P800_IMPL 可切, triton
# hits 计数随证据归档; 基键下 native 委托防回环见 register_a1）。
# ascend910（issue #72）为 AutogradPrivateUse1/PrivateUse1 双键注册。
#
# autograd: AutogradCUDA 是 autograd 键——注册即**替换** torch 为 gelu
# 内置的 autograd kernel, 故必须用 autograd.Function 自建反向节点
# （sdpa 同款, 见其 register.py）。反向用自研 gelu_backward_triton
# （解析公式, FlagFix #5867 涉及的 fused 反向路径按本算子模板重验）。
#
# 调用计数（内存 + 可选文件落地）: 框架级测试跨进程读取, pid 分片避免
# TP 多 worker 并发写竞争（docs/testing.md「pid 分片」）。
from __future__ import annotations

import importlib.util
import json
import os

import torch

CALL_COUNT = {"gelu": 0}
_COUNT_BASE = os.environ.get("A1_GELU_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None

_KERNEL = None          # 注册时绑定的平台 backend 模块（中性 API）
_PLATFORM = None


def _load_kernel():
    """_KERNEL 未注册时的兜底（单元测试直调 backward 场景 → thead 模块）。"""
    if _KERNEL is not None:
        return _KERNEL
    try:
        from .kernel import triton_level as _m
    except ImportError:
        from kernel import triton_level as _m
    return _m


def _bump() -> None:
    CALL_COUNT["gelu"] = CALL_COUNT.get("gelu", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["gelu"] = counts.get("gelu", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


# ── 平台选择（thead-ppu 首平台 + ascend910 + p800-kunlunxin, #72/#64）──
try:  # 包态: ops.gelu.kernel.*（ascend 与 triton 无关, 独立守卫）
    from .kernel import ascend910 as _ascend
except ImportError:
    try:  # 脚本态: OP_DIR 在 sys.path（injection 同款）
        from kernel import ascend910 as _ascend
    except ImportError:
        # 无 torch_npu 环境（CI 打包导入扫描）: 置 None 保持本模块可
        # 导入, 注册/选择时经 _backend_for/_probe_ok 显式报错（不静默）
        _ascend = None

try:  # 包态: ops.gelu.kernel.*
    from .kernel import platform as _platform_mod
    from .kernel import p800_kunlunxin as _p800
    from .kernel import triton_level as _thead
except ImportError:
    try:  # 脚本态: OP_DIR 在 sys.path（injection 同款）
        from kernel import platform as _platform_mod
        from kernel import p800_kunlunxin as _p800
        from kernel import triton_level as _thead
    except ImportError:
        # 纯 CPU/无 triton 环境（CI 打包导入扫描）: 两个 kernel 模块均含
        # 模块级 triton 导入——置 None 保持本模块可导入, 注册时经
        # _backend_for/_probe_ok 显式报错（不静默）
        _platform_mod = _p800 = _thead = None

_BACKENDS = {"thead-ppu": _thead, "ascend910": _ascend,
             "p800-kunlunxin": _p800}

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
    if _thead is not None and _thead._has_ppu_stack():
        _CUDA_IMPL = _thead
        return _CUDA_IMPL
    raise RuntimeError(
        "AutogradCUDA/CUDA 需要 torch_xmlir（P800）或 PPU 栈（thead），"
        "当前环境两者皆无（或显式传 platform=）")


def _backend_for(dispatch_key: str | None, platform=None):
    if platform is not None:
        if platform not in _BACKENDS:
            raise RuntimeError(
                f"未知 platform={platform!r}; 已支持: {sorted(_BACKENDS)}"
                "（新平台接入见 ops/sdpa/PLATFORM.md §5 范式）")
        backend = _BACKENDS[platform]
        if backend is None:
            # 无 triton/torch_npu 环境（CI 打包/CPU 等价验证）: kernel
            # 模块不可导入——显式报错, 不静默
            raise RuntimeError(
                f"gelu 平台 {platform!r} 的 backend 在当前环境不可导入"
                "（需要 triton / torch_npu; 生产/真机环境不受影响）")
        return backend
    if dispatch_key in ("AutogradCUDA", "CUDA"):
        return _cuda_backend()
    if dispatch_key in ("AutogradPrivateUse1", "PrivateUse1"):
        if _ascend is None:
            raise RuntimeError(
                "ascend910 backend 在当前环境不可导入（需要 torch_npu; "
                "生产/真机环境不受影响）")
        return _ascend
    raise RuntimeError(
        f"未知 dispatch_key={dispatch_key!r}; 已支持: AutogradCUDA/CUDA/"
        "AutogradPrivateUse1/PrivateUse1（或显式传 platform）")


def _probe_ok(backend) -> bool:
    if _ascend is not None and backend is _ascend:
        return _ascend._has_ascend_stack()
    if not torch.cuda.is_available():
        return False
    if backend is _p800:
        return _p800._has_kunlunxin_stack()
    if backend is _thead:
        try:
            return any("PPU" in torch.cuda.get_device_name(i)
                       for i in range(torch.cuda.device_count()))
        except Exception:
            return False
    return False


class _GeluFn(torch.autograd.Function):
    """自研 forward + 解析 backward（替代 torch 内置 gelu autograd 节点）。"""

    @staticmethod
    def forward(ctx, x, approximate):
        ctx.approximate = approximate
        ctx.save_for_backward(x)
        if _KERNEL is _ascend:
            return _ascend.gelu_ppu(x, approximate)
        # 包态优先、脚本态 fallback（多算子同进程, type_as 同款）;
        # p800 经 backend.gelu 双实现路由（GELU_P800_IMPL）
        return _load_kernel().gelu(x, approximate)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        if _KERNEL is _ascend:
            grad_x = _ascend.gelu_backward_ppu(
                grad_out.contiguous(), x.contiguous(), ctx.approximate)
            return grad_x, None
        grad_x = _load_kernel().gelu_backward(
            grad_out.contiguous(), x.contiguous(), ctx.approximate)
        return grad_x, None


def gelu_aten(self, approximate="none"):
    """aten::gelu(Tensor self, *, str approximate='none') -> Tensor"""
    _bump()
    if torch.is_grad_enabled() and isinstance(self, torch.Tensor) \
            and self.requires_grad:
        return _GeluFn.apply(self, approximate)
    if _KERNEL is _ascend:
        return _ascend.gelu_ppu(self, approximate)
    return _load_kernel().gelu(self, approximate)


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 gelu 到 aten；Library 对象必须保持引用（否则被回收）。

    dispatch_key: 默认 AutogradCUDA（thead-ppu 算子本地键, sdpa §3c 先例）。
    counter: 可选 dict, 命中计数写入 counter["n"]（op 层拦截验证）。
    platform: 显式平台名（多平台时优先于 dispatch_key 推断）。

    基键 CUDA 口径（C2 注入）: 本算子生产 impl 即自研 Triton kernel
    （无 aten::gelu redispatch）→ 基键注册**无回环**（thead-ppu-c2
    真机逐位一致实证 2026-11-28 卡10）, 无需独立直调 impl; 其余六个
    委托型算子的基键直调差异见各自 kernel.<op>_ppu_direct。
    """
    global _LIB, _KERNEL, _PLATFORM
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={getattr(backend, '__name__', backend)!r}, "
            f"dispatch_key={dispatch_key!r} 需要可用的目标设备")
    # 基键（C2 注入）标记: kernel 层路由关闭（回退的 CUDA redispatch 会
    # 重入自身——评审 2026-11-30 第 4 点; 见 kernel/triton_level.py 头注）
    if dispatch_key == "CUDA":
        try:
            from .kernel import triton_level as _tl
        except ImportError:
            from kernel import triton_level as _tl
        _tl._BASE_KEY_REGISTERED = True
        if _p800 is not None:
            # p800 侧同口径: 基键下 native 委托显式报错（防回环,
            # 见 kernel/p800_kunlunxin.py _BASE_KEY_REGISTERED）
            _p800._BASE_KEY_REGISTERED = True
    fn = gelu_aten
    _KERNEL, _PLATFORM = backend, backend.PLATFORM
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return gelu_aten(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    if backend is _ascend:
        # Ascend 双键: AutogradPrivateUse1 覆盖 grad/no_grad,
        # PrivateUse1 覆盖 inference_mode（torch_npu 基键）。
        for key in ("AutogradPrivateUse1", "PrivateUse1"):
            _LIB.impl("gelu", fn, key)
    else:
        _LIB.impl("gelu", fn, dispatch_key)
    return _LIB


# 统一入口别名（与 A2/B 插件约定对齐，便于框架级注入）
register = register_a1
