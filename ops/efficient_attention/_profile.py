"""Local profile shim for efficient_attention."""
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
    name = name or os.environ.get("EFFICIENT_ATTN_PROFILE") or "ascend910"
    if name in ("ascend910", "ascend"):
        return LocalProfile(
            name="ascend910", vendor="ascend",
            torch_device=os.environ.get("EFFICIENT_ATTN_TEST_DEVICE",
                                        "npu:0"),
            dispatch_key="AutogradPrivateUse1")
    if name == "cpu":
        return LocalProfile("cpu", "cpu", "cpu", "CPU")
    raise ValueError(
        f"unknown efficient_attention profile: {name}（ascend910 / cpu）")
