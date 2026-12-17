# kernel 层直测: 精度 / 哨兵 / 性能（issue #55 交付要求 3）。
#
# 覆盖: 多 dim（尾维/中间维/负维）× 3 dtype × dtype 参数（含
# half_to_float 语义）× 非整倍数尾块（3072/5000/5120, #15a 教训——
# softmax 是行归约, 尾块维度必测）; 大数值输入（×8, 验证减 max 稳定）。
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(OP_DIR.parent.parent))

from reference import softmax_reference  # noqa: E402


def _abserr(got, exp):
    return (got.float() - exp.float()).abs().max().item()


def _sync(dev):
    import torch
    if isinstance(dev, str) and dev.startswith("cuda"):
        torch.cuda.synchronize(torch.device(dev))
    elif isinstance(dev, str) and dev.startswith("npu"):
        torch.npu.synchronize(torch.device(dev))


def _bench(fn, dev, warmup=20, iters=100):
    import time
    for _ in range(warmup):
        fn()
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / iters * 1000


def run(profile):
    import torch

    from kernel import platform as _platform
    softmax_ppu = _platform.backend_fn(
        _platform.get_backend(profile.name), "softmax")

    dev = profile.torch_device
    dts = (torch.float32, torch.float16, torch.bfloat16)
    tol = {torch.float32: 2e-5, torch.float16: 1e-2, torch.bfloat16: 1e-2}
    worst = 0.0

    # 1) 精度: 形状 × dim × dtype（含非整倍数行宽 5000/5120/1023）
    for shape, dim in [((32, 512), -1), ((8, 5000), -1), ((128, 5120), -1),
                       ((4, 8, 5120), -1), ((7, 1023), -1),
                       ((8, 16, 5120), 1), ((4, 64, 128), 2)]:
        for dt in dts:
            x = (torch.randn(*shape, dtype=torch.float32,
                             device=dev) * 8).to(dt)
            got = softmax_ppu(x, dim)
            exp = softmax_reference(x, dim)
            assert got.shape == exp.shape, f"{shape} dim={dim} shape"
            err = _abserr(got, exp)
            assert err < tol[dt], f"softmax {shape} dim={dim} {dt} err={err}"
            worst = max(worst, err)
            # 行和守恒（归一化语义自检）
            s = got.float().sum(dim=dim)
            assert (s - 1).abs().max().item() < 2e-2, f"{shape} 行和≠1"

    # 1b) dtype 参数语义: fp16 输入 + dtype=fp32 → 输出 fp32（ATen 语义）
    x = torch.randn(32, 512, dtype=torch.float16, device=dev) * 8
    got = softmax_ppu(x, -1, torch.float32)
    exp = softmax_reference(x, -1, torch.float32)
    assert got.dtype == torch.float32, f"dtype 参数输出 {got.dtype}"
    err = _abserr(got, exp)
    assert err < 2e-5, f"half_to_float err={err}"
    worst = max(worst, err)

    # 1c) 长维度（65,536 个 fp16 零）与空维度回归（issue #72 复审第 1 点）
    #     fp16 域归约会溢出到全零；本实现 fp32 归约后 cast。
    x_long = torch.zeros(65536, dtype=torch.float16, device=dev)
    got_long = softmax_ppu(x_long, -1)
    assert got_long.dtype == torch.float16
    assert abs(got_long.sum().item() - 1.0) < 1e-3, "长维度行和≠1"
    ref_long = torch.softmax(x_long.float(), -1).to(torch.float16)
    assert _abserr(got_long, ref_long) < 1e-3, "长维度与原生偏差"
    got_long_f32 = softmax_ppu(x_long, -1, torch.float32)
    assert got_long_f32.dtype == torch.float32
    assert abs(got_long_f32.sum().item() - 1.0) < 1e-5
    x_empty = torch.zeros(2, 0, dtype=torch.float16, device=dev)
    assert softmax_ppu(x_empty, -1).shape == (2, 0), "空维度未返回空张量"
    # 复审 #72 新反例: 标量；空张量非法 dim（两平台共用: 与原生对照型断言）
    # 显式 dtype「先 cast 再归约」为 Ascend 组合专属语义，见下方 ascend 分支
    x_exp = torch.tensor([10000.0, 10001.0], dtype=torch.float32,
                         device=dev)
    scalar = torch.tensor(1.0, device=dev)
    for d in (0, -1):
        assert softmax_ppu(scalar, d).item() == 1.0
    try:
        softmax_ppu(torch.empty(0, device=dev), 5)
    except IndexError:
        pass
    else:  # pragma: no cover
        raise AssertionError("空张量非法 dim 未报越界")
    # 复审 #72 第 4 轮: 标量 NaN/±Inf → NaN（与原生对照, 两平台共用）
    for v in (float("nan"), float("inf"), float("-inf")):
        t = torch.tensor(v, device=dev)
        assert torch.isnan(softmax_ppu(t, 0)) == torch.isnan(
            torch.ops.aten.softmax.int(t, 0, None))

    # Ascend 专属语义（thead-ppu 生产包装为「先算后转」, 语义不同 →
    # 显式 fp16 量化断言与 int64/bool 白名单仅在本分支执行, 复审 #72 第 5 轮）
    if profile.name == "ascend910":
        got_exp = softmax_ppu(x_exp, 0, torch.float16)
        ref_exp = torch.ops.aten.softmax.int(x_exp, 0, torch.float16)
        assert got_exp.dtype == torch.float16
        assert torch.equal(got_exp, ref_exp), "显式 dtype 先 cast 语义不一致"
        t70000 = torch.tensor(70000.0, device=dev)
        got16 = softmax_ppu(t70000, 0, torch.float16)
        ref16 = torch.ops.aten.softmax.int(t70000, 0, torch.float16)
        assert (torch.isnan(got16) and torch.isnan(ref16)) \
            or torch.equal(got16, ref16)
        for dt in (torch.int64, torch.bool):
            try:
                softmax_ppu(x_exp, 0, dt)
            except RuntimeError:
                pass
            else:  # pragma: no cover
                raise AssertionError(f"输出 dtype {dt} 未被拒绝")

    # 2) 哨兵: 确定性 + 输入敏感
    x = torch.randn(64, 1024, dtype=torch.float16, device=dev) * 8
    o1 = softmax_ppu(x, -1)
    assert torch.equal(o1, softmax_ppu(x, -1)), "同输入两次调用不一致"
    assert not torch.equal(o1, softmax_ppu(-x, -1)), \
        "输出不随输入变化（疑似静默 no-op）"

    # 3) 性能: 短采样, attention scores 典型形态
    #    (Ascend fp32 组合路径显存放大, 按 profile 缩小采样 shape——
    #     精度用例不变; 4096² 尾块/带宽口径保持)
    perf_shape = ((4, 8, 4096, 4096) if str(dev).startswith("npu")
                  else (16, 32, 4096, 4096))
    x = torch.randn(*perf_shape, dtype=torch.float16, device=dev) * 8
    t_ms = _bench(lambda: softmax_ppu(x, -1), dev)
    bytes_ = x.numel() * x.element_size() * 2
    native_t = _bench(lambda: torch.softmax(x, -1), dev)

    return {"ok": True, "max_err": round(worst, 10),
            "sentinel": "deterministic+sensitive",
            "latency_ms": round(t_ms, 4),
            "native_latency_ms": round(native_t, 4),
            "GBps": round(bytes_ / t_ms / 1e6, 2)}


def perf_cases(profile):
    from common.perf import PerfCase

    def make(p):
        import torch
        x = torch.randn(16, 32, 4096, 4096, dtype=torch.float16,
                        device=p.torch_device) * 8
        from kernel import platform as _platform
        softmax_ppu = _platform.backend_fn(
            _platform.get_backend(p.name), "softmax")
        return lambda: softmax_ppu(x, -1)

    def bw(t):
        return {"GBps": 16 * 32 * 4096 * 4096 * 2 * 2 / t / 1e6}

    return [PerfCase("ops.softmax.native", group="ops", level="kernel",
                     make_fn=make, derived=bw)]


if __name__ == "__main__":
    from _profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "thead-ppu")))
