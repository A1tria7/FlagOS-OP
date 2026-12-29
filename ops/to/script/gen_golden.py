#!/usr/bin/env python3
"""按 goldendata/inputs_spec.yaml 生成 to 黄金输入与参考输出。

用法:
  python3 script/gen_golden.py --device cpu
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parents[1]


def _load_reference():
    p = HERE / "reference.py"
    spec = importlib.util.spec_from_file_location("op_reference", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.to_reference


SPECIALS = {
    "zeros": lambda t: t.reshape(-1).__setitem__(slice(0, 8), 0.0),
    "large": lambda t: t.reshape(-1).__setitem__(slice(8, 16), 1e3),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", default=str(HERE / "goldendata/inputs_spec.yaml"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(HERE / "goldendata"))
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.spec).read_text())
    ref_fn = _load_reference()
    data_dir = Path(args.out) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    index = {"op": spec["op"], "device": args.device, "files": []}
    n = 0
    for case in spec["cases"]:
        copy_flag = bool(case.get("copy", False))
        for shape in case["shapes"]:
            for dt_name in case["dtypes"]:
                for tdt_name in case.get("target_dtypes", case["dtypes"]):
                    dt = getattr(torch, dt_name)
                    tdt = getattr(torch, tdt_name)
                    for layout in case.get("layouts", ["contig"]):
                        if layout.startswith("view") and len(shape) < 2:
                            continue
                        for k in range(spec["seeds_per_case"]):
                            seed = spec["seed_base"] + n
                            g = torch.Generator().manual_seed(seed)
                            dist = torch.randn if case["distribution"] == "normal" else torch.rand
                            base = (dist(*shape, generator=g).to(dt) * case["scale"]).contiguous()
                            for sp in case.get("special", []):
                                SPECIALS[sp](base)
                            inp = base if layout == "contig" else base.transpose(0, 1)
                            if layout == "view_contig":
                                mf_tag = "contiguous_format"
                                mf = torch.contiguous_format
                            elif layout == "view":
                                mf_tag = "preserve_format"
                                mf = torch.preserve_format
                            else:
                                mf_tag = None
                                mf = None
                            expected = ref_fn(inp, dtype=tdt, copy=copy_flag, memory_format=mf)
                            expect_alias = bool(expected is inp)
                            stag = "x".join(str(s) for s in shape)
                            ctag = "copy1" if copy_flag else "copy0"
                            name = f"{case['name']}_{dt_name}_to_{tdt_name}_{layout}_{ctag}_{stag}_s{k}.pt"
                            torch.save(
                                {
                                    "base": base.cpu(),
                                    "expected": expected.clone().cpu(),
                                    "expected_stride": list(expected.stride()),
                                    "expect_alias": expect_alias,
                                    "copy": copy_flag,
                                    "shape": list(shape),
                                    "dtype": dt_name,
                                    "target_dtype": tdt_name,
                                    "layout": layout,
                                    "memory_format": mf_tag,
                                    "seed": seed,
                                    "case": case["name"],
                                },
                                data_dir / name,
                            )
                            sha = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()[:16]
                            index["files"].append({"file": f"data/{name}", "sha256_16": sha})
                            n += 1
    (Path(args.out) / "index.json").write_text(json.dumps(index, indent=2))
    print(f"[gen-golden] {n} 组 → {data_dir}（index.json 已写）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
