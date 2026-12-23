"""Biren TP=1 in-process vLLM evidence checks, also usable on CPU."""
from __future__ import annotations

import math
import os
import re
import sys


def registration(injected):
    """Check the bridge used by sitecustomize, including its actual counter."""
    import torch

    bridge = sys.modules.get("a1_aten_ops")
    info = bridge.get_reg_info("matmul") if bridge else None
    counter = bridge.get_counter("matmul") if bridge else None
    if injected:
        if (not info or info["impl_requested"] != "native" or not info["impl_applied"]
                or not info["counter_passed"] or counter is None):
            raise RuntimeError(f"public Matmul A1 registration failed: {info!r}")
        for key in ("PrivateUse1", "AutogradPrivateUse1"):
            if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::matmul", key):
                raise RuntimeError(f"missing Matmul {key}")
    elif info is not None or counter is not None or "_a1reg_matmul" in sys.modules:
        raise RuntimeError("unexpected baseline Matmul A1 injection")
    return dict(pid=os.getpid(), info=info, count=counter["n"] if counter is not None else 0)


def engine_identity(llm):
    client = llm.llm_engine.engine_core
    core = getattr(client, "engine_core", None)
    if type(client).__name__ != "InprocClient" or type(core).__name__ != "EngineCore":
        raise RuntimeError(f"expected in-process EngineCore, got {type(client)} / {type(core)}")
    return dict(pid=os.getpid(), client=type(client).__name__, core=type(core).__name__,
                executor=type(core.model_executor).__name__)


def validate_engine(data, injected, prompts):
    rows = data["results"]
    engine = data["engine"]
    before, after = data["before"], data["after"]
    if (data["engine_mode"] != "in-process-v1" or engine["client"] != "InprocClient"
            or engine["executor"] != "UniProcExecutor" or data["device_count"] != 1
            or engine["core"] != "EngineCore" or engine["pid"] != data["driver_pid"]
            or any(s["pid"] != engine["pid"] for s in (before, after))
            or data["engine_config"]["tensor_parallel_size"] != 1
            or data["engine_config"]["dtype"] != "bfloat16"):
        raise ValueError("unexpected Biren execution process or configuration")
    if not injected and any(s["info"] is not None or s["count"] != 0 for s in (before, after)):
        raise ValueError("non-zero baseline injection")
    if injected and not all(s["info"] and s["info"]["impl_requested"] == "native"
                            and s["info"]["impl_applied"] and s["info"]["counter_passed"]
                            for s in (before, after)):
        raise ValueError("registration not proven")
    if [r["prompt_token_ids"] for r in rows] != prompts or not prompts:
        raise ValueError("missing or duplicated prompt")
    for row in rows:
        ids = row["output_token_ids"]
        if len(ids) != 4 or any(type(i) is not int or not 0 <= i < 256 for i in ids):
            raise ValueError("invalid generated tokens")


def validate_hit(entry, data):
    stack = entry["stack"]
    pid = entry["pid"]
    if (pid != data["engine"]["pid"] or pid != data["driver_pid"]
            or data["engine_mode"] != "in-process-v1"):
        raise ValueError("unexpected in-process worker PID")
    if any(re.search(r"dummy|profil[ei]|warm_?up|probe", f["function"], re.I) for f in stack):
        raise ValueError("startup or probe call")
    model = any("/vllm/model_executor/models/" in f["file"] and
                f["function"] in {"predict", "forward", "compute_logits"} for f in stack)
    worker = any(f["function"] == "execute_model" and
                 ("/vllm/" in f["file"] or "/vllm_br/" in f["file"]) and
                 ("worker" in f["file"] or "model_runner" in f["file"]) for f in stack)
    core = any(f["file"].endswith("/vllm/v1/engine/core.py") and
               f["function"].startswith("step") for f in stack)
    if not (model and worker and core):
        raise ValueError("require real EngineCore step, worker execution and model frames")
    left, right = entry["inputs"]
    a, b = left["shape"], right["shape"]
    if (entry["op"] != "aten::matmul" or entry["implementation"] != "kernel.backends.biren.matmul_biren"
            or entry["dispatch_key"] != "PrivateUse1" or entry["backend"] != "native"
            or not entry["inference"] or len(a) < 2 or len(b) < 2 or min(a+b) <= 0
            or a[-1] != b[-2] or a[:-2] != b[:-2]
            or entry["fallback"] is not None or entry["vendor_mm"] != math.prod(a[:-2])
            or entry["output_shape"] != a[:-1]+[b[-1]]
            or any(t["device"] != "supa:0" or t["dtype"] != "torch.bfloat16"
                   or len(t["shape"]) != len(t["stride"]) for t in (left, right))):
        raise ValueError("invalid Biren implementation, route, dtype, device or shape")


def verify_shards(run_dir, injected, records):
    """Reconcile the in-process generation window with the public A1 counter."""
    import json

    pid = injected["driver_pid"]
    count_dir = run_dir / "count"
    shard = count_dir / f"matmul_hits_{pid}.json"
    if list(count_dir.glob("matmul_hits_*.json")) != [shard]:
        raise ValueError("missing or unexpected Matmul counter PID")
    data = json.loads(shard.read_text())
    times = data["hit_times"]
    start, end = injected["started_at_unix"], injected["finished_at_unix"]
    if (data["pid"] != pid or data["op"] != "matmul" or len(times) != data["hits"]
            or any(not isinstance(t, (float, int)) for t in times)
            or sum(t < start for t in times) != injected["before"]["count"]
            or sum(t <= end for t in times) != injected["after"]["count"]
            or sum(start <= t <= end for t in times) != len(records)):
        raise ValueError("PID counter and generation window do not agree")
    observed = [t for t in times if start <= t <= end]
    for i, (stamp, record) in enumerate(zip(observed, records)):
        if (stamp > record["started_at"] + 1e-6
                or (i and stamp < records[i - 1]["finished_at"] - 1e-6)):
            raise ValueError("counter timestamp outside call boundaries")
    if records and list(run_dir.glob("hits.*.jsonl")) != [run_dir / f"hits.{pid}.jsonl"]:
        raise ValueError("trace PID mismatch")


def generate(llm, params_cls, prompts, args):
    """Keep initialisation and result serialization outside each generate window."""
    import time

    sampling = dict(max_tokens=4, temperature=0.0, detokenize=False, ignore_eos=True,
                    seed=args.seed, logprobs=256, prompt_logprobs=256)
    inputs = [{"prompt_token_ids": p} for p in prompts]
    windows = []
    for phase in ["warmup", "correctness"] + ["measured"] * 5:
        params = params_cls(**sampling)
        if args.marker:
            args.marker.write_text(phase)
        try:
            start = time.time()
            t = time.perf_counter()
            outputs = llm.generate(inputs, params, use_tqdm=False)
            seconds = time.perf_counter() - t
            end = time.time()
        finally:
            if args.marker:
                args.marker.unlink(missing_ok=True)
        results = []
        for output in outputs:
            candidate, = output.outputs
            ids = list(output.prompt_token_ids)
            lp = output.prompt_logprobs
            if not lp or len(lp) != len(ids):
                raise ValueError("missing prompt logprobs")
            results.append(dict(
                request_id=output.request_id, prompt_token_ids=ids,
                output_token_ids=list(candidate.token_ids), finish_reason=candidate.finish_reason,
                prompt_logprobs=[float(lp[i][ids[i]].logprob) for i in range(1, len(ids))],
                logprobs=[{str(k): float(v.logprob) for k, v in s.items()} for s in candidate.logprobs]))
        windows.append(dict(phase=phase, start=start, end=end, seconds=seconds, results=results))
        print(phase, seconds, [r["output_token_ids"] for r in results], flush=True)
    return windows, sampling


def evaluate(root, tests):
    """Recompute from the three original engine records and both PID shards."""
    import json
    from collections import Counter

    from common.perf import classify_delta
    # These pure output checks share Matmul's fixed 256-token Gemma3n protocol.
    from ops.matmul.test.mlu_c2 import compare, timing
    from ops.matmul.test.real_model import audit_hits
    from ops.matmul.test.real_model_runner import PROMPTS
    from scripts.c2_acceptance import decide

    names = ["baseline", "baseline_repeat", "injected"]
    if [t["name"] for t in tests] != names or any(t["exit_code"] for t in tests):
        raise ValueError("incomplete engine runs")
    runs, comparisons, times = {}, {}, {}
    for name, test in zip(names, tests):
        data = json.loads((root / (name + ".json")).read_text())
        validate_engine(data, name == "injected", PROMPTS)
        if (data["driver_pid"] != test["pid"] or data["engine"] != test["engine"]
                or data["before"] != test["before"] or data["after"] != test["after"]):
            raise ValueError("engine PID or registration record mismatch")
        runs[name] = data
        anchor = runs["baseline"]
        if (data["sampling"] != anchor["sampling"] or data["results"] != data["windows"][1]["results"]
                or data["runner_sha256"] != anchor["runner_sha256"]):
            raise ValueError("sampling, correctness record or runner changed")
        comparisons[name] = compare(anchor, data)
        times[name] = timing(data)
    injected = runs["injected"]
    if not {"torch_br", "vllm_br", "vllm.v1.engine.core", "vllm_br.v1.worker.worker"} <= set(
            injected["installed_source_sha256"]):
        raise ValueError("missing installed Biren worker identity")
    if len({d["driver_pid"] for d in runs.values()}) != 3:
        raise ValueError("expected three isolated engine processes")
    records = [json.loads(line) for path in root.glob("hits.*.jsonl")
               for line in path.read_text().splitlines()]
    verify_shards(root, injected, records)
    routing = audit_hits(records, injected, set(), "PrivateUse1", "native", biren=True)
    phases = Counter()
    windows = []
    for window in injected["windows"]:
        hits = [r for r in records if window["start"] <= r["started_at"]
                <= r["finished_at"] <= window["end"]]
        if not hits:
            raise ValueError(f"no model hits in {window['phase']} window")
        phases[window["phase"]] += len(hits)
        windows.append(dict(phase=window["phase"], start=window["start"], end=window["end"],
                            calls=len(hits), vendor_mm=sum(r["vendor_mm"] for r in hits)))
    native = min(times[n]["median"] for n in names[:2])
    delta = times["injected"]["median"] / native - 1
    correct = all(c["passed"] for c in comparisons.values())
    total = sum(phases.values())
    if total != len(records):
        raise ValueError("calls outside generation windows")
    result = dict(
        baseline=dict(rc=tests[0]["exit_code"], ok=True),
        baseline_repeat=dict(rc=tests[1]["exit_code"], ok=True),
        inject=dict(rc=tests[2]["exit_code"], ok=True),
        routing=routing, comparisons=comparisons, windows=windows,
        sampling=injected["sampling"], forward_hits=total - phases["warmup"],
        hit_attribution={"by_role": {"engine/worker": dict(phases)}},
        hit_attribution_check=dict(hits_total=len(records), phase_attributed_total=total,
                                   consistent=len(records) == total),
        correctness=dict(evidence_complete=True, correctness_verdict="PASS" if correct else "FAIL",
                         prompt_logprob_same_path=dict(max_abs_diff=max(
                             c["prompt_max"] for c in comparisons.values()))),
        perf=dict(runs=times, delta=delta, gate_verdict=classify_delta(delta, .20, .30),
                  rule="scripts/perf_compare.py defaults vs faster native median, trace included"))
    result.update(decide(result, mode="accept"))
    return result


def configure(model):
    """Test-only layout compatibility for the locked BR1xx plugin, all engines."""
    import json
    from importlib.metadata import version
    from pathlib import Path

    config = json.loads((Path(model) / "config.json").read_text())
    if (config["architectures"] != ["Gemma3nForCausalLM"]
            or version("vllm-br") != "0.21.0+br1xx"
            or version("torch-br") != "1.8.7.20800+br1xx"):
        return
    if os.environ.get("BRTB_ENABLE_SUPA_FALLBACK") != "0":
        raise RuntimeError("SUPA CPU fallback must be disabled")
    bind_unembed()
    bind_scale()
    bind_attention()
    bind_linear()
    bind_identity_weight()
    bind_rope()
    print("Biren Gemma3n layout adapters enabled, SUPA only", flush=True)


def bind_identity_weight():
    """SUPA RMSNorm needs the optional, unregistered all-ones scale on device."""
    import torch
    from vllm_br.model_executor.layers.layernorm import SUPARMSNorm

    original = SUPARMSNorm.forward_oot

    def forward(module, x, *args, **kwargs):
        if not module.has_weight and module.weight.device.type == "cpu" and x.device.type == "supa":
            module.weight = module.weight.to(x.device)
        result = original(module, x, *args, **kwargs)
        # The plugin unsqueezes 2-D inputs and leaves its batch axis behind.
        if isinstance(result, torch.Tensor) and result.shape == (1, *x.shape):
            return result.squeeze(0)
        return result

    SUPARMSNorm.forward_oot = forward


def bind_rope():
    """Use installed vLLM RoPE on SUPA with the plugin's duplicated Half cache."""
    import torch
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

    def forward(module, positions, query, key=None):
        if query.device.type != "supa" or not module.is_neox_style or module.op_type != "Half":
            raise RuntimeError("expected SUPA NeoX Half layout")
        d = module.rotary_dim // 2
        cache = torch.cat((module.cos_cache[:, :d], module.sin_cache[:, :d]), -1)
        if cache.device != query.device:
            raise RuntimeError("off-device RoPE cache")
        return RotaryEmbedding.forward_static(
            positions, query, key, module.head_size, module.rotary_dim,
            cache.to(query.dtype), module.is_neox_style,
        )

    RotaryEmbedding.forward_oot = forward


def bind_scale():
    """Materialize a split-die slice before the vendor dtype conversion."""
    from vllm.model_executor.models.gemma3n import Gemma3nAltUp
    original = Gemma3nAltUp.scale_corrected_output

    def scale(module, corrected):
        return original(module, corrected.clone())

    Gemma3nAltUp.scale_corrected_output = scale


def bind_linear():
    """Keep the loaded [out, in] layout for Gemma3n replicated F.linear layers."""
    import vllm_br.model_executor.layers.linear  # noqa: F401 (install vendor patches first)
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod, ReplicatedLinear
    original = UnquantizedLinearMethod.process_weights_after_loading

    def process(method, layer):
        if isinstance(layer, ReplicatedLinear) and layer.weight.device.type == "supa":
            if tuple(layer.weight.shape) != (layer.output_size, layer.input_size):
                raise RuntimeError("unexpected replicated weight layout")
            return
        return original(method, layer)

    UnquantizedLinearMethod.process_weights_after_loading = process


def bind_attention():
    """The vendor attention and KV store expect [1, tokens, features]."""
    import vllm_br.attention.layer  # noqa: F401
    from vllm.model_executor.models.gemma3n import Attention
    original = Attention.forward

    def forward(layer, query, key, value, *args, **kwargs):
        if query.ndim == 2:
            result = original(layer, query.unsqueeze(0), key.contiguous().unsqueeze(0),
                              value.contiguous().unsqueeze(0), *args, **kwargs)
            return result.view_as(query)
        return original(layer, query, key, value, *args, **kwargs)

    Attention.forward = forward


def bind_unembed():
    """Preserve AltUp semantics without writing through split-die views."""
    import torch
    from vllm.model_executor.models import gemma3n

    def unembed(module, hidden):
        rows = [hidden[..., i].clone() for i in range(module.config.altup_num_inputs)]
        target = torch.mean(rows[0] ** 2, dim=-1, keepdim=True) ** 0.5
        for i in range(1, len(rows)):
            row = module.altup_unembed_projections[i - 1](rows[i])
            norm = torch.mean(row ** 2, dim=-1, keepdim=True) ** 0.5
            rows[i] = row * (target / torch.maximum(norm, gemma3n.EPS))
        return torch.stack(rows, dim=-1).mean(dim=-1)

    gemma3n.Gemma3nTextModel.altup_unembed = unembed
