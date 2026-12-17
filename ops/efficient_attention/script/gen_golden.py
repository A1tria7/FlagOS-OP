#!/usr/bin/env python3
"""efficient_attention 黄金生成: fp64 CPU 参考（out/lse/dq/dk/dv）。

矩阵（复审 #81 二轮）: 3 形状（含非整块 S）× 3 seeds × 2 mask ×
{standard, zeros_q, large_values} 特殊输入 × 3 dtype。

用法: python3 script/gen_golden.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "goldendata" / "data"

sys.path.insert(0, str(HERE))
from reference import efficient_attention_reference  # noqa: E402


def _fp64_ref(q, k, v, causal, scale):
    """复用 ops/efficient_attention/reference.py（模板标准入口）。"""
    out, lse, dq, dk, dv = efficient_attention_reference(q, k, v,
                                                         causal=causal,
                                                         scale=scale)
    return out, lse, dq, dk, dv


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.pt"):
        old.unlink()
    import yaml

    spec = yaml.safe_load((HERE / "goldendata" / "inputs_spec.yaml")
                          .read_text())
    B, H, D = spec["B"], spec["H"], spec["D"]
    index = {"op": "efficient_attention", "device": "cpu", "files": []}
    count = 0
    for shape in spec["shapes"]:
        S = shape["S"]
        for dn in spec["dtypes"]:
            dtype = getattr(torch, dn)
            for causal in spec["causal"]:
                for seed_no in range(spec["seeds_per_shape"]):
                    for special in ([None] + spec["specials"]):
                        seed = spec["seed_base"] + count
                        g = torch.Generator().manual_seed(seed)
                        q = torch.randn(B, S, H, D, generator=g)
                        k = torch.randn(B, S, H, D, generator=g)
                        v = torch.randn(B, S, H, D, generator=g)
                        if special == "zeros_q":
                            q = torch.zeros_like(q)
                        elif special == "large_values":
                            q = q * 30.0
                            v = v * 30.0
                        q = q.to(dtype)
                        k = k.to(dtype)
                        v = v.to(dtype)
                        scale = D ** -0.5
                        # reference.py 直接收 BSHD（内部转 BHSD fp64 计算）
                        out, lse, dq, dk, dv = _fp64_ref(
                            q, k, v, causal, scale)
                        name = (f"{count:04d}_{dn}_S{S}_c{int(causal)}_"
                                f"s{seed_no}"
                                + (f"_{special}" if special else "") + ".pt")
                        path = OUT / name
                        if count < 2:
                            print("[gen-shape]", name, "out",
                                  tuple(out.shape), "dq", tuple(dq.shape))
                        torch.save({"q": q, "k": k, "v": v,
                                    "causal": causal, "scale": scale,
                                    "special": special,
                                    "expected_out": out.to(dtype),
                                    "expected_lse": lse.float(),
                                    "expected_dq": dq.to(dtype),
                                    "expected_dk": dk.to(dtype),
                                    "expected_dv": dv.to(dtype)}, path)
                        index["files"].append(
                            {"file": name, "dtype": dn, "S": S,
                             "causal": bool(causal), "seed_no": seed_no,
                             "special": special, "shape": [B, S, H, D]})
                        count += 1
    (OUT / "index.json").write_text(json.dumps(index, indent=2))
    print(f"efficient_attention golden: {count} cases -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
