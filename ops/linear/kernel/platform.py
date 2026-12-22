"""linear 多平台 facade（thead/ascend/p800/mlu590/biren）。

测试 / 脚本只认这里的中性 API, 平台差异收在各后端模块:

  - ``thead-ppu``      -> kernel/thead_ppu.py       (issue #55 首平台)
  - ``ascend910``      -> kernel/ascend910.py       (issue #72)
  - ``p800-kunlunxin`` -> kernel/p800_kunlunxin.py  (issue #64, 本轮)
  - ``mlu590``         -> kernel/mlu590.py
  - ``biren``          -> kernel/biren.py
"""
from __future__ import annotations

import importlib

_OP = "linear"   # facade 所属算子（错误信息引用; 审阅 2026-12-03: {"title"} 曾为未定义名 → NameError）
PLATFORM_MODULES = {
    "thead-ppu": "thead_ppu",
    "ascend910": "ascend910",
    "p800-kunlunxin": "p800_kunlunxin",
    "mlu590": "mlu590",
    "biren": "biren",
}

# A1 拦截 key: thead/p800 为 AutogradCUDA（known-issues #19.3: inference_mode
# 零命中为平台边界; CUDA 基键分层见中央 configs/devices/*.yaml）; Ascend 双键
# （AutogradPrivateUse1 覆盖 grad/no_grad, PrivateUse1 覆盖 inference_mode——
# torch_npu 基键）。
DISPATCH_KEYS = {"thead-ppu": "AutogradCUDA",
                 "ascend910": "AutogradPrivateUse1",
                 "p800-kunlunxin": "AutogradCUDA",
                 "mlu590": "AutogradPrivateUse1",
                 "biren": "AutogradPrivateUse1"}
ASCEND_BASE_KEY = "PrivateUse1"


def get_backend(profile_name: str):
    """profile 名 → 平台 backend 模块（中性 API: linear）。"""
    try:
        mod_name = PLATFORM_MODULES[profile_name]
    except KeyError:
        raise RuntimeError(
            f"{_OP} 不支持 profile={profile_name!r}, 已交付: "
            f"{sorted(PLATFORM_MODULES)}") from None
    return importlib.import_module(f".{mod_name}", __package__)


def backend_fn(backend, name: str):
    """按中性名取 backend 函数（thead 模块保留 *_ppu 历史命名）。"""
    candidates = (name, f"{name}_ppu")
    for candidate in candidates:
        fn = getattr(backend, candidate, None)
        if fn is not None:
            return fn
    raise AttributeError(f"{backend.__name__} 未提供 {candidates}")


def synchronize(dev: str) -> None:
    import torch

    if str(dev).startswith("cuda"):
        torch.cuda.synchronize(torch.device(dev))
    elif str(dev).startswith("npu"):
        torch.npu.synchronize(torch.device(dev))
    elif str(dev).startswith("mlu"):
        torch.mlu.synchronize(torch.device(dev))
    elif str(dev).startswith("supa"):
        torch.supa.synchronize()
    else:
        raise RuntimeError(f"没有 {dev!r} 对应的 synchronize 实现")
