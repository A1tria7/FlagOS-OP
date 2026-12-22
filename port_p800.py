#!/usr/bin/env python3
"""一次性移植脚本: 六个稠密算子目录接入 p800-kunlunxin 第二平台（issue #64）。

机械改造（embedding/MERGE.md 七步范式）:
  1. kernel/p800_kunlunxin.py（已手写; gelu 为自研 Triton, 其余为原生委托）
  2. kernel/thead_ppu.py 追加中性别名
  3. kernel/platform.py 新建（中性 facade）
  4. register.py: _BACKENDS 双平台 + 栈身份路由 + _KERNEL 中性绑定
  5. _profile.py: p800 分支
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 每 op: (目录名, thead 中性名映射 {neutral: ppu_name}, p800 中性名集合)
OPS = {
    "linear": {"thead": {"linear": "linear_ppu"}, "p800": ["linear"]},
    "layer_norm": {"thead": {"layer_norm": "layer_norm_ppu",
                             "layer_norm_stats": "layer_norm_stats_ppu",
                             "layer_norm_backward": "layer_norm_backward_ppu"},
                   "p800": ["layer_norm", "layer_norm_stats", "layer_norm_backward"]},
    "native_layer_norm": {"thead": {"native_layer_norm": "native_layer_norm_ppu",
                                    "native_layer_norm_backward": "native_layer_norm_backward_ppu"},
                          "p800": ["native_layer_norm", "native_layer_norm_backward"]},
    "softmax": {"thead": {"softmax": "softmax_ppu"}, "p800": ["softmax"]},
    "_softmax": {"thead": {"_softmax": "_softmax_ppu"}, "p800": ["_softmax"]},
    "gelu": {"thead_module": "triton_level",
             "thead": {"gelu": "gelu_triton", "gelu_backward": "gelu_backward_triton"},
             "p800": ["gelu", "gelu_backward"]},
}

FACADE = '''"""{title} 多平台 facade（第二平台出现; ops/embedding/kernel/platform.py 范式）。

测试 / 脚本只认这里的中性 API, 平台差异收在各后端模块:

  - ``thead-ppu``      -> kernel/{thead_mod}.py       (issue #55 首平台)
  - ``p800-kunlunxin`` -> kernel/p800_kunlunxin.py  (issue #64, 本轮)
"""
from __future__ import annotations

import importlib

PLATFORM_MODULES = {{"thead-ppu": "{thead_mod}", "p800-kunlunxin": "p800_kunlunxin"}}

# A1 拦截 key: 两平台同为 AutogradCUDA（known-issues #19.3: inference_mode
# 零命中为平台边界; CUDA 基键分层见中央 configs/devices/*.yaml）
DISPATCH_KEYS = {{"thead-ppu": "AutogradCUDA", "p800-kunlunxin": "AutogradCUDA"}}


def get_backend(profile_name: str):
    """profile 名 → 平台 backend 模块（中性 API）。"""
    try:
        mod_name = PLATFORM_MODULES[profile_name]
    except KeyError:
        raise RuntimeError(
            f"{{title}} 不支持 profile={{profile_name!r}}, 已交付: "
            f"{{sorted(PLATFORM_MODULES)}}") from None
    return importlib.import_module(f".{{mod_name}}", __package__)


def synchronize(dev: str) -> None:
    import torch

    if str(dev).startswith("cuda"):
        torch.cuda.synchronize(torch.device(dev))
    else:
        raise RuntimeError(f"没有 {{dev!r}} 对应的 synchronize 实现")
'''

PROFILE_P800 = '''    if name in ("p800-kunlunxin", "p800", "kunlunxin"):
        # issue #64: XMLIR 栈（XPU 经 XMLIR 伪装为 CUDA 张量）。容器默认
        # CUDA_VISIBLE_DEVICES=1,2 → cuda:1 = 物理 XPU2（known-issues #5 的
        # 物理 XPU1 有 KL_XID 历史, 不作默认; 环境锁 p800-kunlunxin-gems5）。
        return LocalProfile(
            name="p800-kunlunxin",
            vendor="kunlunxin",
            torch_device=os.environ.get("{env}", "cuda:1"),
            dispatch_key="AutogradCUDA",
        )
'''

REGISTER_HEADER_PATCH = '''try:  # 包态: ops.{name}.kernel.*
    from .kernel import platform as _platform_mod
    from .kernel import p800_kunlunxin as _p800
    from .kernel import {thead_import} as _thead
except ImportError:  # 脚本态: OP_DIR 在 sys.path（injection 同款）
    from kernel import platform as _platform_mod
    from kernel import p800_kunlunxin as _p800
    from kernel import {thead_import} as _thead

_BACKENDS = {{"thead-ppu": _thead, "p800-kunlunxin": _p800}}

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
'''

KERNEL_DEF = '''
_KERNEL = None          # 注册时绑定的平台 backend 模块（中性 API）
_PLATFORM = None
'''

REPLACE_IMPORT_PATTERNS = [
    # (旧的 try/except 导入块前缀, 缩进)
    ('''        try:
            from .kernel.thead_ppu import {ppu}
        except ImportError:
            from kernel.thead_ppu import {ppu}
''', '        ', '{neutral}'),
    ('''    try:
        from .kernel.thead_ppu import {ppu}
    except ImportError:
        from kernel.thead_ppu import {ppu}
''', '    ', '{neutral}'),
    ('''        try:
            from .kernel.triton_level import {ppu}
        except ImportError:
            from kernel.triton_level import {ppu}
''', '        ', '{neutral}'),
    ('''    try:
        from .kernel.triton_level import {ppu}
    except ImportError:
        from kernel.triton_level import {ppu}
''', '    ', '{neutral}'),
]


def patch_register(name: str, cfg: dict) -> None:
    p = ROOT / "ops" / name / "register.py"
    s = p.read_text()
    thead_import = cfg.get("thead_module", "thead_ppu")

    # 1) 先删旧块（_BACKENDS .. _probe_ok 末尾）, 记住起点
    import re
    m = re.search(
        r"_BACKENDS = \{[^}]*\}\s*def _backend_for.*?(?=(\n\n(class |def )|\Z))",
        s, re.S)
    assert m, f"{name}: old _backend_for block not found"
    start = m.start()
    s = s[:start] + s[m.end():]

    # 2) 在原位插入新头（后端 import + 双平台 _BACKENDS + 栈路由）
    hdr = REGISTER_HEADER_PATCH.format(name=name, thead_import=thead_import)
    s = s[:start] + hdr + s[start:]

    # 3) _KERNEL 全局
    m = re.search(r"^_LIB = None$", s, re.M)
    assert m, f"{name}: _LIB anchor"
    s = s[:m.end()] + "\n" + KERNEL_DEF + s[m.end():]

    # 4) kernel 导入替换为 _KERNEL 中性调用
    for neutral, ppu in cfg["thead"].items():
        done = False
        for pat, _indent, _neu in REPLACE_IMPORT_PATTERNS:
            block = pat.format(ppu=ppu)
            if block in s:
                s = s.replace(block, "")
                done = True
                break
        assert done, f"{name}: import pattern for {ppu} not found"
        # 函数体改走 _KERNEL 中性 API（调用点: return X(...) / = X(...)）
        s = s.replace(f"return {ppu}(", f"return _KERNEL.{neutral}(")
        s = s.replace(f"= {ppu}(", f"= _KERNEL.{neutral}(")

    # 5) register_a1: _probe_ok 分支 + 绑定 _KERNEL/_PLATFORM
    m = re.search(r"def _probe_ok\(backend: str\) -> bool:.*?(?=\n\nclass |\ndef )", s, re.S)
    if m:
        probe_new = '''def _probe_ok(backend) -> bool:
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
'''
        s = s[:m.start()] + probe_new + s[m.end():]
    m = re.search(r"(    global _LIB(?:, _KERNEL, _PLATFORM)?\n)", s)
    assert m, f"{name}: register_a1 global anchor"
    if "_KERNEL" not in m.group(1):
        s = s.replace(m.group(1), "    global _LIB, _KERNEL, _PLATFORM\n")
    m = re.search(r"(fn = \w+\n)", s)
    assert m, f"{name}: fn anchor in register_a1"
    s = s.replace(m.group(1), m.group(1) + "    _KERNEL, _PLATFORM = backend, backend.PLATFORM\n")
    p.write_text(s)
    print("register patched:", name)


def patch_profile(name: str) -> None:
    p = ROOT / "ops" / name / "_profile.py"
    s = p.read_text()
    if "p800-kunlunxin" in s:
        print("profile already patched:", name)
        return
    import re
    env = {"linear": "LINEAR_TEST_DEVICE", "layer_norm": "LN_TEST_DEVICE",
           "native_layer_norm": "NLN_TEST_DEVICE", "softmax": "SOFTMAX_TEST_DEVICE",
           "_softmax": "SOFTMAX_P_TEST_DEVICE", "gelu": "GELU_TEST_DEVICE"}[name]
    m = re.search(r'(    if name == "cpu":\n)', s)
    assert m, f"{name}: cpu branch anchor"
    s = s.replace(m.group(1), PROFILE_P800.format(env=env) + m.group(1))
    # 错误信息里的已交付列表
    s = re.sub(r"（内置 ([^）]*)）", lambda mm: f"（内置 {mm.group(1)} / p800-kunlunxin）", s, count=1)
    p.write_text(s)
    print("profile patched:", name)


def add_aliases(name: str, cfg: dict) -> None:
    thead_mod = cfg.get("thead_module", "thead_ppu")
    p = ROOT / "ops" / name / "kernel" / f"{thead_mod}.py"
    s = p.read_text()
    if "多平台 facade 的中性别名" in s:
        return
    lines = ["", "", "# 多平台 facade 的中性别名（kernel/platform.py 路由; p800_kunlunxin 同款）"]
    for neutral, ppu in cfg["thead"].items():
        lines.append(f"{neutral} = {ppu}")
    p.write_text(s + "\n".join(lines) + "\n")
    print("aliases added:", name, thead_mod)


def add_facade(name: str, cfg: dict) -> None:
    p = ROOT / "ops" / name / "kernel" / "platform.py"
    if p.exists():
        return
    thead_mod = cfg.get("thead_module", "thead_ppu")
    p.write_text(FACADE.format(title=name, thead_mod=thead_mod))
    print("facade added:", name)


for name, cfg in OPS.items():
    add_aliases(name, cfg)
    add_facade(name, cfg)
    patch_register(name, cfg)
    patch_profile(name)
print("ALL DONE")
