#!/usr/bin/env python3
"""Check the public A1 bridge and marker-gated inference telemetry."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from a1_aten_ops import get_counter, get_reg_info
from ops.matmul._profile import load_profile


def main() -> None:
    pid = os.getpid()
    hits = Path(os.environ["MATMUL_A1_TRACE_FILE"].replace("{pid}", str(pid)))
    marker = Path(os.environ["MATMUL_A1_TRACE_MARKER"])
    counter = get_counter("matmul")
    assert counter is not None and get_reg_info("matmul")["counter_passed"]
    assert not marker.exists() and not hits.exists()

    device = load_profile(os.environ["A1_PLATFORM"]).torch_device
    with torch.inference_mode():
        a = torch.ones((3, 2), device=device)
        b = torch.ones((2, 2), device=device)
        torch.matmul(a, b)
        assert not hits.exists(), "A1 logged a hit outside the marker window"
        before = counter["n"]
        marker.touch()
        try:
            assert torch.equal(torch.matmul(a, b), torch.full((3, 2), 2., device=device))
        finally:
            marker.unlink()
    records = [json.loads(line) for line in hits.read_text().splitlines()]
    assert len(records) == 1 and counter["n"] == before + 1
    assert records[0]["dispatch_key"] == "CUDA" and records[0]["inference"]
    print(f"A1 marker probe passed: {device}, one CUDA inference hit")


if __name__ == "__main__":
    main()
