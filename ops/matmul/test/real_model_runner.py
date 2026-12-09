#!/usr/bin/env python3
"""Run the installed vLLM EngineCore with explicit token inputs (C2)."""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

# tyf-2026-11-04-fix; tyf <tyanfeng@mail.ustc.edu.cn>

# Spawned EngineCore imports this module too. Diagnostic timeout stacks apply
# only to this test and help distinguish engine startup from model execution.
if os.environ.get("FLAGOS_MATMUL_C2_DEBUG") == "1":
    faulthandler.dump_traceback_later(90, repeat=True)

PROMPTS = [[2, 17, 31, 45],
           [2] + list(range(10, 20)),
           [2] + list(range(30, 58))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--marker", type=Path)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--seed", type=int, default=20261104)
    ap.add_argument("--memory-utilization", type=float, default=0.05)
    args = ap.parse_args()

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    kwargs = dict(
        model=args.model, tensor_parallel_size=args.tensor_parallel_size,
        enforce_eager=True, disable_custom_all_reduce=True,
        max_model_len=128, max_num_seqs=3,
        max_num_batched_tokens=128, gpu_memory_utilization=args.memory_utilization,
        dtype=args.dtype, seed=args.seed, disable_log_stats=True,
        trust_remote_code=False, skip_tokenizer_init=True,
        enable_prefix_caching=False, enable_chunked_prefill=True,
        # Both checkpoint layers use full_attention. Its unused HF window
        # field otherwise propagates into the vendor cache configuration.
        disable_sliding_window=True,
        max_logprobs=256,
    )
    print("C2 engine config: " + json.dumps(kwargs), flush=True)
    llm = LLM(**kwargs)
    print("C2 EngineCore ready; starting measured generation", flush=True)
    start = time.time()
    if args.marker is not None:
        args.marker.write_text(json.dumps({"driver_pid": os.getpid(), "start": start}))
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": p} for p in PROMPTS],
            SamplingParams(max_tokens=4, temperature=0.0, detokenize=False,
                           ignore_eos=True, logprobs=256),
            use_tqdm=False,
        )
        results = []
        for output in outputs:
            candidate = output.outputs[0]
            results.append({
                "prompt_token_ids": list(output.prompt_token_ids),
                "output_token_ids": list(candidate.token_ids),
                "logprobs": [{str(k): float(v.logprob) for k, v in step.items()}
                             for step in candidate.logprobs],
                "finish_reason": candidate.finish_reason,
            })
    finally:
        if args.marker is not None:
            args.marker.unlink(missing_ok=True)
    record = {
        "consumer_type": "Gemma3nForCausalLM / installed vLLM EngineCore",
        "evidence_level": "C2", "driver_pid": os.getpid(),
        "started_at_unix": start, "finished_at_unix": time.time(),
        "engine_config": kwargs, "torch": torch.__version__, "vllm": vllm.__version__,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "model_manifest": json.loads((Path(args.model) / "manifest.json").read_text()),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "results": results,
    }
    plugin_root = Path(importlib.util.find_spec("vllm_fl").origin).parent
    installed_files = {
        "vllm_gemma3n": Path(vllm.__file__).parent / "model_executor/models/gemma3n.py",
        "vllm_fl_model_runner": plugin_root / "worker/model_runner.py",
        "vllm_fl_policy": plugin_root / "dispatch/config/kunlunxin.yaml",
    }
    record["installed_source_sha256"] = {
        key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for key, path in installed_files.items()
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print("C2 output token ids: " + json.dumps([r["output_token_ids"] for r in results]), flush=True)


if __name__ == "__main__":
    main()
