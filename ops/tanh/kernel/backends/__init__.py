"""tanh 的平台后端选择器。"""
from __future__ import annotations

import importlib
import importlib.util
from functools import lru_cache

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>


@lru_cache(maxsize=None)
def get_backend(device_type: str):
    """返回当前运行时专用后端；没有专用后端时返回 ``None``。"""
    if device_type == "cuda" and importlib.util.find_spec("torch_xmlir"):
        return importlib.import_module(f"{__package__}.kunlunxin")
    return None
