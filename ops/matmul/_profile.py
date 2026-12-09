"""Local profile shim for standalone matmul execution."""
from __future__ import annotations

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


def load_profile(name: str | None = None) -> LocalProfile:
    name = name or os.environ.get("MATMUL_PROFILE")
    if name is None:
        if __package__:
            from .kernel.backends import detect_platform
        else:
            from kernel.backends import detect_platform
        name = detect_platform() or "cpu"
    if name in ("thead-ppu", "thead", "ppu", "thead-ppu-zw810e", "thead-ppu-c2"):
        return LocalProfile(
            name="thead-ppu" if name != "thead-ppu-c2" else name,
            vendor="thead",
            torch_device=os.environ.get(
                "MATMUL_TEST_DEVICE", "cuda:10" if name == "thead-ppu-c2" else "cuda:6"),
            dispatch_key="AutogradCUDA",
        )
    if name in ("p800-kunlunxin", "p800-kunlunxin-gems5"):
        return LocalProfile(name, "kunlunxin",
                            os.environ.get("MATMUL_TEST_DEVICE", "cuda:1"),
                            "AutogradCUDA")
    if name == "cpu":
        return LocalProfile("cpu", "cpu", "cpu", "CPU")
    raise ValueError(f"unknown matmul profile: {name}")
