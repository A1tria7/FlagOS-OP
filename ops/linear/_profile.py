"""Local profile shim for standalone linear operator execution."""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass


@dataclass
class LocalProfile:
    name: str
    vendor: str
    torch_device: str
    dispatch_key: str

    def summary(self) -> str:
        return (f"{self.name} [vendor={self.vendor} "
                f"dev={self.torch_device} key={self.dispatch_key}]")


def _is_ppu_stack() -> bool:
    """PPU 栈识别（与 ops/gelu/_profile.py 同款双路探测）。"""
    try:
        from triton.runtime import driver
        if "PPU" in type(driver.active).__name__:
            return True
    except Exception:
        pass
    try:
        import torch
        return torch.cuda.is_available() and any(
            "PPU" in torch.cuda.get_device_name(i)
            for i in range(torch.cuda.device_count())
        )
    except Exception:
        return False


def load_profile(name: str | None = None) -> LocalProfile:
    name = name or os.environ.get("LINEAR_PROFILE")
    if name is None:
        try:
            import torch_mlu  # noqa: F401
            name = "mlu590"
        except ImportError:
            try:
                import torch_xmlir  # noqa: F401
                name = "p800-kunlunxin"
            except ImportError:
                if _is_ppu_stack():
                    name = "thead-ppu"
                else:
                    try:
                        import torch_npu  # noqa: F401
                        name = "ascend910"
                    except ImportError:
                        try:
                            import torch_br  # noqa: F401
                            import br_generator  # noqa: F401
                            name = "biren"
                        except ImportError:
                            name = "cpu"
    if name in ("thead-ppu", "thead", "ppu", "thead-ppu-zw810e"):
        # 与 gelu/_profile.py 同口径: AutogradCUDA（sdpa §3c 先例）、物理卡 6
        return LocalProfile(
            name="thead-ppu",
            vendor="thead",
            torch_device=os.environ.get("LINEAR_TEST_DEVICE", "cuda:6"),
            dispatch_key="AutogradCUDA",
        )
    if name in ("ascend910", "ascend"):
        return LocalProfile(
            name="ascend910",
            vendor="ascend",
            torch_device=os.environ.get("LINEAR_TEST_DEVICE", "npu:0"),
            dispatch_key="AutogradPrivateUse1",
        )
    if name in ("p800-kunlunxin", "p800", "kunlunxin"):
        # issue #64: XMLIR 栈（XPU 经 XMLIR 伪装为 CUDA 张量）。容器默认
        # CUDA_VISIBLE_DEVICES=1,2 → cuda:1 = 物理 XPU2（known-issues #5 的
        # 物理 XPU1 有 KL_XID 历史, 不作默认; 环境锁 p800-kunlunxin-gems5）。
        return LocalProfile(
            name="p800-kunlunxin",
            vendor="kunlunxin",
            torch_device=os.environ.get("LINEAR_P800_DEVICE", "cuda:1"),
            dispatch_key="AutogradCUDA",
        )
    if name in ("mlu590", "cambricon", "mlu-baseline"):
        importlib.import_module("torch_mlu")
        return LocalProfile(
            name="mlu590",
            vendor="cambricon",
            torch_device=os.environ.get("LINEAR_TEST_DEVICE", "mlu:0"),
            dispatch_key="AutogradPrivateUse1",
        )
    if name in ("biren", "biren166m", "biren-c2-vllm"):
        importlib.import_module("torch_br")
        importlib.import_module("br_generator")
        return LocalProfile(
            name="biren",
            vendor="biren",
            torch_device=os.environ.get("LINEAR_TEST_DEVICE", "supa:0"),
            dispatch_key="AutogradPrivateUse1",
        )
    if name == "cpu":
        return LocalProfile("cpu", "cpu", "cpu", "CPU")
    raise ValueError(
        f"unknown linear profile: {name}"
        "（内置 thead-ppu / ascend910 / p800-kunlunxin / mlu590 / biren / cpu）"
    )
