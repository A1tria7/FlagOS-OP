"""spmm 多平台 facade（第二平台出现时启用; ops/embedding/kernel/platform.py 同范式）。

测试 / 脚本只认这里的中性 API, 平台差异收在本目录各后端模块:

  - ``thead-ppu``      -> kernel/thead_ppu.py       (issue #57 首平台)
  - ``p800-kunlunxin`` -> kernel/p800_kunlunxin.py  (issue #66, 本轮)
"""
from __future__ import annotations

import importlib

PLATFORM_MODULES = {"thead-ppu": "thead_ppu", "p800-kunlunxin": "p800_kunlunxin",
                    "ascend910": "ascend910"}

# A1 拦截 key: thead/p800 注册 AutogradCUDA（原生 autograd 断链, 自带反向）;
# Ascend 双键（AutogradPrivateUse1 覆盖 grad/no_grad, PrivateUse1 覆盖
# inference_mode）。
DISPATCH_KEYS = {"thead-ppu": "AutogradCUDA", "p800-kunlunxin": "AutogradCUDA",
                 "ascend910": "AutogradPrivateUse1"}


def get_backend(profile_name: str):
    """profile 名 → 平台 backend 模块（中性 API: spmm / spmm_backward）。"""
    try:
        mod_name = PLATFORM_MODULES[profile_name]
    except KeyError:
        raise RuntimeError(
            f"spmm 不支持 profile={profile_name!r}, 已交付: "
            f"{sorted(PLATFORM_MODULES)}") from None
    return importlib.import_module(f".{mod_name}", __package__)


def spmm(backend, csr, dense):
    """中性 API: 两个后端模块都暴露 ``spmm`` / ``spmm_backward``。"""
    return backend.spmm(csr, dense)


def spmm_backward(backend, csr, dense, grad_out):
    return backend.spmm_backward(csr, dense, grad_out)


def synchronize(dev: str) -> None:
    import torch

    if str(dev).startswith("cuda"):
        torch.cuda.synchronize(torch.device(dev))
    elif str(dev).startswith("npu"):
        torch.npu.synchronize(torch.device(dev))
    else:
        raise RuntimeError(f"没有 {dev!r} 对应的 synchronize 实现")
