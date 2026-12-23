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


def mlu_worker():
    """Apply the same layout-only adapter in all spawned MLU engine processes."""
    import torch_mlu_ops
    original = torch_mlu_ops.fused_rms_norm

    def aligned(x, residual, *args, **kwargs):
        if residual is None and x.stride(-1) != 1:
            x = x.contiguous()
        return original(x, residual, *args, **kwargs)

    torch_mlu_ops.fused_rms_norm = aligned
    print(f"MLU layout adapter pid={os.getpid()}", flush=True)


if __name__ == "__mp_main__" and os.environ.get("MATMUL_MLU_RUNNER") == "1":
    mlu_worker()
    if "MATMUL_MLU_AUDIT" in os.environ:
        from ops.matmul.test.mlu_worker import install
        install(Path(os.environ["MATMUL_MLU_AUDIT"]), os.environ["MATMUL_MLU_A1"] == "1")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--marker", type=Path)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--seed", type=int, default=20261104)
    ap.add_argument("--memory-utilization", type=float, default=0.05)
    ap.add_argument("--profile", default="p800-kunlunxin-gems5")
    args = ap.parse_args()

    if args.profile in ("mlu590", "cambricon"):
        os.environ["MATMUL_MLU_RUNNER"] = "1"
    biren = args.profile.startswith("biren")
    if biren:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    if biren:
        import torch_br
        import br_generator  # noqa: F401
        from ops.matmul.test import biren_c2

        if torch.supa.device_count() != 1:
            raise RuntimeError("Biren C2 requires one visible physical device")
        print("Matmul A1 preflight", biren_c2.registration(bool(args.marker)), flush=True)
        # The TP=1 in-process core already owns the public registration.
        # Do not register it again in Python helpers spawned by the plugin.
        os.environ.pop("FLAGOS_A1_ATEN_INJECT", None)
    import vllm
    from vllm import LLM, SamplingParams

    if biren:
        biren_c2.configure(args.model)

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
        # Transformers 5 validates Gemma3n's integer window. Both layers
        # use full attention. Keep its config intact on MLU.
        disable_sliding_window=args.profile not in ("mlu590", "cambricon"),
        max_logprobs=256,
    )
    if biren:
        kwargs["block_size"] = 128
    print("C2 engine config: " + json.dumps(kwargs), flush=True)
    llm = LLM(**kwargs)
    print("C2 EngineCore ready; starting measured generation", flush=True)
    if args.profile in ("mlu590", "cambricon") and "MATMUL_MLU_AUDIT" in os.environ:
        from ops.matmul.test.mlu_worker import generate
        return generate(llm, SamplingParams, PROMPTS, kwargs, args)
    if biren:
        engine = biren_c2.engine_identity(llm)
        before = biren_c2.registration(bool(args.marker))
        windows, sampling = biren_c2.generate(llm, SamplingParams, PROMPTS, args)
        after = biren_c2.registration(bool(args.marker))
        start, finish = windows[0]["start"], windows[-1]["end"]
        results = windows[1]["results"]
    else:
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
            finish = time.time()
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
    model_config = json.loads((Path(args.model) / "config.json").read_text())
    architecture = (model_config.get("architectures") or ["unknown"])[0]
    record = {
        "consumer_type": f"{architecture} / installed vLLM EngineCore",
        "evidence_level": "C2", "driver_pid": os.getpid(),
        "started_at_unix": start, "finished_at_unix": finish,
        "engine_config": kwargs, "torch": torch.__version__, "vllm": vllm.__version__,
        "engine_mode": ("in-process-v1" if args.profile.startswith("biren")
                        else "multiprocess-v1"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "BIREN_VISIBLE_DEVICES": os.environ.get("BIREN_VISIBLE_DEVICES"),
        "model_manifest": json.loads((Path(args.model) / "manifest.json").read_text()),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "results": results,
    }
    model_module = {
        "Gemma3nForCausalLM": "gemma3n.py",
        "LlamaForCausalLM": "llama.py",
        "GPT2LMHeadModel": "gpt2.py",
    }.get(architecture)
    installed_files = {}
    if biren:
        import sys
        record.update(engine=engine, before=before, after=after, windows=windows,
                      sampling=sampling, device_count=torch.supa.device_count())
        for name, module in list(sys.modules.items()):
            if name in {"torch_br", "vllm_br", "vllm.v1.engine.core",
                        "vllm.model_executor.layers.rotary_embedding.base"} or (
                    name.startswith("vllm_br.") and name.endswith((
                        "linear", "layernorm", "rotary_embedding", "worker", "model_runner"))):
                if getattr(module, "__file__", None):
                    installed_files[name] = Path(module.__file__)
    if model_module:
        installed_files[f"vllm_{architecture}"] = (
            Path(vllm.__file__).parent / "model_executor/models" / model_module
        )
    vllm_fl_spec = importlib.util.find_spec("vllm_fl")
    if vllm_fl_spec is not None and vllm_fl_spec.origin is not None:
        plugin_root = Path(vllm_fl_spec.origin).parent
        installed_files["vllm_fl_model_runner"] = plugin_root / "worker/model_runner.py"
        policy = plugin_root / "dispatch/config/kunlunxin.yaml"
        if policy.is_file():
            installed_files["vllm_fl_policy"] = policy
    record["installed_source_sha256"] = {
        key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for key, path in installed_files.items() if path.is_file()
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print("C2 output token ids: " + json.dumps([r["output_token_ids"] for r in results]), flush=True)


if __name__ == "__main__":
    main()
