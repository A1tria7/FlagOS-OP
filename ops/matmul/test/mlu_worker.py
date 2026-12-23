"""Process-local instrumentation for the MLU TP=1 Gemma3n C2 test only."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install(root, inject):
    import torch
    import torch_mlu  # noqa: F401
    from ops.matmul import register
    from ops.matmul.kernel.backends import mlu590

    if torch.mlu.device_count() != 1:
        raise RuntimeError("expected one visible MLU")
    pid = os.getpid()
    stream = (root / f"worker.{pid}.jsonl").open("x", buffering=1)

    def emit(**data):
        print(json.dumps(dict(pid=pid, time=time.time(), **data)), file=stream)

    emit(kind="init", injection=inject, visible=os.environ["MLU_VISIBLE_DEVICES"],
         sources={Path(m.__file__).name: digest(m.__file__)
                  for m in (register, mlu590, sys.modules[__name__])})
    tally = (root / f"aten.{pid}").open("xb", buffering=0)
    bump = register._bump

    def counted():
        bump()
        tally.write(b"1")

    register._bump = counted
    if not inject:
        return
    # Only observe the two functions registered by this call. Leave dispatcher,
    # supports, fallback and autograd decisions to the real implementation.
    counter = {}
    original = torch.library.Library.impl
    launch = mlu590._matmul_kernel.run
    launches = 0
    seen = set()

    def run(*args, **kwargs):
        nonlocal launches
        result = launch(*args, **kwargs)
        if not kwargs.get("warmup", False):
            launches += 1
        return result

    mlu590._matmul_kernel.run = run

    def hook(lib, op, fn, dispatch_key="", *args, **kwargs):
        if lib.ns != "aten" or op != "matmul":
            return original(lib, op, fn, dispatch_key, *args, **kwargs)
        # Read the actual closure, not the requested backend label.
        forward = inspect.getclosurevars(fn).nonlocals["forward"]

        def observe(a, b):
            start, previous = time.time(), launches
            result = fn(a, b)
            frame = sys._getframe(1)
            stack = []
            scheduled = []
            while frame is not None:
                code = frame.f_code
                stack.append((code.co_filename, code.co_name, frame.f_lineno))
                if code.co_name == "execute_model" and code.co_filename.endswith("model_runner.py"):
                    scheduler = frame.f_locals.get("scheduler_output")
                    scheduled = list(getattr(scheduler, "num_scheduled_tokens", {}).values())
                    break
                if code.co_name in ("_get_prompt_logprobs_dict", "_dummy_run", "_dummy_sampler_run"):
                    break
                frame = frame.f_back
            site = tuple(stack)
            if site not in seen:
                seen.add(site)
                emit(kind="stack", stack=stack, site=len(seen))
                sites[site] = len(seen)
            emit(kind="matmul", start=start, scheduled=scheduled, site=sites[site], n=counter["n"],
                 key=dispatch_key, backend=forward.__module__ + "." + forward.__name__,
                 launches=launches-previous, shape=[list(a.shape), list(b.shape)],
                 output=list(result.shape), dtype=str(a.dtype), device=str(a.device),
                 inference=torch.is_inference_mode_enabled())
            return result

        return original(lib, op, observe, dispatch_key, *args, **kwargs)

    sites = {}
    with patch.object(torch.library.Library, "impl", hook):
        register.register_a1("AutogradPrivateUse1", platform="mlu590",
                             impl="triton", counter=counter)
    emit(kind="registered", keys=[k for k in ("AutogradPrivateUse1", "PrivateUse1")
                                  if torch._C._dispatch_has_kernel_for_dispatch_key(
                                      "aten::matmul", k)])


def generate(llm, params_cls, prompts, kwargs, args):
    """Measure only the blocking generate call. Serialize outside timing."""
    from importlib import metadata
    import torch
    import vllm
    import vllm_mlu
    from vllm.platforms import current_platform

    model = Path(args.model)
    sampling = dict(max_tokens=4, temperature=0.0, detokenize=False,
                    ignore_eos=True, logprobs=256, prompt_logprobs=1, seed=args.seed)
    inputs = [{"prompt_token_ids": p} for p in prompts]
    windows = []
    for phase in ["warmup", "correctness"] + ["measured"] * 5:
        params = params_cls(**sampling)
        start = time.time()
        t = time.perf_counter()
        outputs = llm.generate(inputs, params, use_tqdm=False)
        elapsed = time.perf_counter() - t
        end = time.time()
        results = []
        for out in outputs:
            candidate, = out.outputs
            ids = list(out.prompt_token_ids)
            plp = out.prompt_logprobs
            if not plp or len(plp) != len(ids):
                raise RuntimeError("missing teacher-forced prompt logprobs")
            results.append(dict(
                prompt_token_ids=ids, output_token_ids=list(candidate.token_ids),
                prompt_logprobs=[float(plp[i][ids[i]].logprob) for i in range(1, len(ids))],
                logprobs=[{str(k): float(v.logprob) for k, v in step.items()}
                          for step in candidate.logprobs],
                finish_reason=candidate.finish_reason, request_id=out.request_id))
        windows.append(dict(phase=phase, start=start, end=end, seconds=elapsed, results=results))
        print(phase, elapsed, [r["output_token_ids"] for r in results], flush=True)
    paths = [Path(vllm.__file__).parent / "model_executor/models/gemma3n.py",
             Path(vllm_mlu.__file__), Path(inspect.getfile(type(current_platform))),
             Path(__file__), Path(__file__).with_name("real_model_runner.py")]
    record = dict(driver_pid=os.getpid(), windows=windows, engine_config=kwargs,
                  sampling=sampling, platform=type(current_platform).__name__,
                  model_manifest=json.loads((model / "manifest.json").read_text()),
                  installed_source_sha256={str(p): digest(p) for p in paths},
                  packages={p: metadata.version(p) for p in
                            ("torch", "torch_mlu", "triton", "flag-gems", "vllm", "vllm_mlu")},
                  MLU_VISIBLE_DEVICES=os.environ["MLU_VISIBLE_DEVICES"],
                  CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  device_count=torch.mlu.device_count())
    with args.out.open("x") as f:
        json.dump(record, f, allow_nan=False)
