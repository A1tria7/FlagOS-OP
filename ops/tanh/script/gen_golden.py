#!/usr/bin/env python3
"""为 aten::tanh 生成可复现 CPU 黄金数据。"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

# wt-2026-12-19-fix
# wt <liyanze1560495@hotmail.com>


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor(shape, generator, scale, dtype):
    value = torch.randn(tuple(shape), generator=generator) * scale
    return value.to(dtype)


def _save(data_dir: Path, index: dict, payload: dict, meta: dict) -> None:
    number = len(index["files"])
    filename = f"{number:04d}_{meta['tag']}_{meta['dtype']}.pt"
    path = data_dir / filename
    torch.save(payload, path)
    index["files"].append({"file": filename, "sha256": _sha256(path), **meta})


def main() -> int:
    from ops.tanh.reference import tanh_reference

    spec = yaml.safe_load((HERE / "goldendata/inputs_spec.yaml").read_text(
        encoding="utf-8"))
    data_dir = HERE / "goldendata/data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for path in data_dir.glob("*.pt"):
        path.unlink()
    index = {"op": "tanh", "authority": "cpu-fp32", "files": []}

    random_spec = spec["cases"]["random"]
    for dtype_name, shape, seed_id in itertools.product(
            random_spec["dtypes"], random_spec["shapes"],
            range(random_spec["seeds_per_case"])):
        seed = spec["seed_base"] + len(index["files"])
        generator = torch.Generator().manual_seed(seed)
        dtype = getattr(torch, dtype_name)
        x = _tensor(shape, generator, random_spec["scale"], dtype)
        expected = tanh_reference(x)
        torch.testing.assert_close(expected, torch.tanh(x))
        _save(data_dir, index, {"x": x, "expected": expected}, {
            "tag": "forward", "dtype": dtype_name, "shape": list(shape),
            "seed": seed,
        })

    backward = spec["cases"]["backward"]
    for dtype_name, shape, seed_id in itertools.product(
            backward["dtypes"], backward["shapes"],
            range(backward["seeds_per_case"])):
        seed = spec["seed_base"] + len(index["files"])
        generator = torch.Generator().manual_seed(seed)
        dtype = getattr(torch, dtype_name)
        x = _tensor(shape, generator, backward["scale"], dtype)
        grad = _tensor(shape, generator, 1.0, dtype)
        output = tanh_reference(x)
        expected = (grad.float() * (1.0 - output.float().square())).to(dtype)
        _save(data_dir, index, {
            "x": x, "grad": grad, "expected": expected,
        }, {"tag": "backward", "dtype": dtype_name,
            "shape": list(shape), "seed": seed})

    special = spec["cases"]["special"]
    parsed = [{"inf": float("inf"), "-inf": -float("inf"),
               "nan": float("nan")}.get(str(v), v) for v in special["values"]]
    for dtype_name in special["dtypes"]:
        dtype = getattr(torch, dtype_name)
        x = torch.tensor(parsed, dtype=dtype)
        _save(data_dir, index, {"x": x, "expected": tanh_reference(x)}, {
            "tag": "special", "dtype": dtype_name, "shape": list(x.shape),
        })

    empty = spec["cases"]["empty"]
    for dtype_name in empty["dtypes"]:
        x = torch.empty(empty["shape"], dtype=getattr(torch, dtype_name))
        _save(data_dir, index, {"x": x, "expected": tanh_reference(x)}, {
            "tag": "empty", "dtype": dtype_name, "shape": list(x.shape),
        })

    (data_dir / "index.json").write_text(json.dumps(
        index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"tanh golden: {len(index['files'])} cases -> {data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
