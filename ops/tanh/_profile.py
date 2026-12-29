"""tanh 独立执行使用的 profile 适配层。"""
from __future__ import annotations

import os
from dataclasses import replace

from common.device import load_profile as _load_common_profile

# wt-2026-12-19-fix
# wt <liyanze1560495@hotmail.com>


def load_profile(name: str = "p800-kunlunxin-gems5"):
    """加载中央 profile，并允许隔离容器覆盖逻辑设备号。

    生产 profile 仍保持仓库声明的 ``cuda:1``；单卡隔离复测可设置
    ``TANH_TEST_DEVICE=cuda:0``，不改动中央设备配置。
    """
    profile = _load_common_profile(name)
    device = os.environ.get("TANH_TEST_DEVICE")
    if device:
        visible = device.split(":", 1)[1] if ":" in device else device
        profile = replace(profile, torch_device=device,
                          visible_devices=visible)
    if profile.name == "p800-kunlunxin-gems5":
        profile = replace(profile, dispatch_key="AutogradCUDA")
    return profile
