"""Record the physical <-> logical card mapping used for the RC3 run.

No kernel is launched: a 2 GiB buffer is allocated on logical cuda:0 and xpu-smi is
sampled while it is held, so the physical card that serves logical cuda:0 is the one
whose memory usage grows. Also prints torch/xmlir visibility under the current
CUDA_VISIBLE_DEVICES.
"""
import os
import re
import subprocess

import torch
import torch_xmlir  # noqa: F401  (vendor extension must load before any device query)


def rows():
    out = subprocess.run(["xpu-smi"], capture_output=True, text=True, timeout=30).stdout
    result, index = [], None
    for line in out.splitlines():
        head = re.match(r"^\s*\|\s*(\d+)\s+P800.*?\|\s*([0-9a-fA-F]+:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])", line)
        if head:
            index = (int(head.group(1)), head.group(2).lower())
            continue
        usage = re.search(r"(\d+)MiB\s*/\s*(\d+)MiB", line)
        if index and usage:
            result.append((index[0], index[1], int(usage.group(1))))
            index = None
    return result


print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("device_count =", torch.cuda.device_count())
print("device_name(0) =", torch.cuda.get_device_name(0))
before = dict((i, used) for i, _pci, used in rows())
buffer = torch.empty(256 * 1024 * 1024, dtype=torch.float32, device="cuda:0")  # 1 GiB
after = dict((i, used) for i, _pci, used in rows())
print("xpu-smi memory usage before -> after allocating 1 GiB on logical cuda:0:")
grown = []
for index, _pci, _used in rows():
    delta = after[index] - before[index]
    mark = "  <== logical cuda:0" if delta > 512 else ""
    print(f"  XPU{index}: {before[index]} MiB -> {after[index]} MiB (delta {delta:+d} MiB){mark}")
    if delta > 512:
        grown.append(index)
pci = {i: p for i, p, _ in rows()}
for index in grown:
    print(f"RESULT: logical cuda:0 is served by physical XPU{index} (PCI {pci[index]})")
if len(grown) != 1:
    raise SystemExit(f"ambiguous mapping: {grown}")
