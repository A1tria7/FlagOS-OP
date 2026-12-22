# 真实 vLLM 的 A1 aten 多算子框架级验证编排。
#
# 做什么:
#   1. 生成/复用一个小模型（FLAGOS_MODEL_PATH 优先，否则临时生成 tiny Llama）。
#   2. 基线跑一次真实 vLLM 前向（无注入）。
#   3. 注入跑一次（sitecustomize 在每个 vLLM 子进程内注册本仓库的 9 个
#      A1 aten 算子）。
#   4. 断言: 输出逐位一致；且至少一个被注入算子被真实前向消费（计数 > 0）。
#
# 这是「第 4 步 应用层」的落地: 先前的 ops/<op>/test/framework_level.py
# 用等价 torch API 子进程模拟，这里换成真实 vLLM。
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
INJECTION = ROOT / "injection"

# wt-2026-11-20-fix

# 算子 → 计数文件环境变量（与 ops/<op>/register.py 一致）
COUNT_ENV = {
    "type_as": "A1_TYPE_AS_COUNT_FILE",
    "clone": "A1_CLONE_COUNT_FILE",
    "contiguous": "A1_CONTIGUOUS_COUNT_FILE",
    "copy_": "A1_COPY_COUNT_FILE",
    "dropout": "A1_DROPOUT_COUNT_FILE",
    "empty_like": "A1_EMPTY_LIKE_COUNT_FILE",
    "empty_strided": "A1_EMPTY_STRIDED_COUNT_FILE",
    "item": "A1_ITEM_COUNT_FILE",
    "_local_scalar_dense": "A1_LSD_COUNT_FILE",
    "embedding": "A1_EMBEDDING_COUNT_FILE",
    "sdpa_math": "A1_SDPA_MATH_COUNT_FILE",
    "sigmoid": "A1_SIGMOID_COUNT_FILE",
    "linear": "A1_LINEAR_COUNT_FILE",
    "layer_norm": "A1_LAYER_NORM_COUNT_FILE",
    "native_layer_norm": "A1_NATIVE_LAYER_NORM_COUNT_FILE",
    "matmul": "A1_MATMUL_COUNT_FILE",
    "gelu": "A1_GELU_COUNT_FILE",
    "softmax": "A1_SOFTMAX_COUNT_FILE",
    "_softmax": "A1_SOFTMAX_PRIVATE_COUNT_FILE",
}

# 模块级计数文件存在短名和完整 aten schema 两种历史格式。显式限定
# 合法键，避免把 PID、时间戳等整数元数据误算为命中次数。
COUNT_PAYLOAD_KEYS = {op: (op,) for op in COUNT_ENV}
COUNT_PAYLOAD_KEYS.update({
    "embedding": ("aten::embedding", "embedding"),
    "sdpa_math": (
        "aten::_scaled_dot_product_attention_math", "sdpa_math"),
    "sigmoid": ("sigmoid", "aten::sigmoid"),
})

# 注入相关环境变量（基线子进程必须显式清空——issue #72 复审第 2 点：
# 父进程若设置 FLAGOS_A1_ATEN_INJECT=1，基线不能继承注入）。
INJECT_ENV_VARS = (
    "FLAGOS_A1_ATEN_INJECT", "FLAGOS_A1_OPS", "FLAGOS_A1_IMPL",
    "FLAGOS_TEMPLATES_ROOT", "A1_DISPATCH_KEY", "FLAGOS_C2_COUNT_DIR",
    "FLAGOS_C2_DUMP_INTERVAL_S", "FLAGOS_C2_DUMP_MODE",
    "FLAGOS_SDPA_MATH_ATTN", "A1_SDPA_MATH_IMPL", "A1_SDPA_CONSUMER",
    "A1_SDPA_EVIDENCE_FILE", "A1_SDPA_GRADPROBE",
    "FLAGOS_C2_RUN_ID", "A1_SIGMOID_CONSUMER",
    "A1_SIGMOID_EVIDENCE_FILE",
) + tuple(COUNT_ENV.values())


def vllm_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("vllm") is not None


def ensure_model() -> str:
    """返回可用模型路径。FLAGOS_MODEL_PATH 优先，否则生成 tiny Llama。"""
    env = os.environ.get("FLAGOS_MODEL_PATH")
    if env and Path(env, "config.json").is_file():
        return env
    d = Path(tempfile.gettempdir()) / "flagos_tiny_llama"
    if (d / "config.json").is_file():
        return str(d)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (LlamaConfig, LlamaForCausalLM,
                              PreTrainedTokenizerFast)

    words = ["<unk>", "<s>", "</s>", "<pad>", "the", "future", "of", "AI",
             "is", "bright", "hello", "world", "a", "b", "c", "1", "2", "3",
             "machine", "learning", "model", "data", "test", "prompt"]
    vocab = {w: i for i, w in enumerate(words)}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>",
                            eos_token="</s>", unk_token="<unk>",
                            pad_token="<pad>").save_pretrained(str(d))
    cfg = LlamaConfig(vocab_size=len(vocab), hidden_size=64,
                      intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4,
                      max_position_embeddings=256, bos_token_id=1,
                      eos_token_id=2, pad_token_id=3)
    import torch
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).save_pretrained(str(d))
    return str(d)


def _run(model: str, out_json: str, *, inject: bool, count_dir: str,
         dispatch_key: str, extra_env: dict | None = None,
         ops: str | None = None, run_id: str | None = None) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(INJECTION), str(ROOT), env.get("PYTHONPATH", "")])
    env["VLLM_LOGGING_LEVEL"] = "WARNING"
    # 基线/注入隔离（审阅 2026-12-03 第 2 点 + issue #72 复审第 2 点）:
    # 先无条件清除父进程可能残留的注入变量——基线绝不继承注册（否则
    # 基线也载入注入, 零注入口径失真）; 注入组再显式设置。定向探针
    # 变量对两组都设置（baseline/injected 同输入对照所需）, 但探针本身
    # 不注册任何 A1 实现。
    for k in INJECT_ENV_VARS:
        env.pop(k, None)
    if run_id:
        env["FLAGOS_C2_RUN_ID"] = run_id
    for k, v in (extra_env or {}).items():
        if inject or k in (
                "A1_ENGINE_PROBE_OPS", "A1_PROBE_DEVICE",
                "CUDA_VISIBLE_DEVICES", "XPU_VISIBLE_DEVICES",
                "A1_VLLM_TP", "A1_VLLM_EXECUTOR", "A1_VLLM_SEED",
                "FLAGOS_C2_LOGICAL_DEVICE", "USE_FLAGGEMS",
                "A1_SIGMOID_CONSUMER", "A1_SIGMOID_EVIDENCE_FILE"):
            env[k] = v
    if inject:
        env["FLAGOS_A1_ATEN_INJECT"] = "1"
        env["FLAGOS_TEMPLATES_ROOT"] = str(ROOT)
        env["A1_DISPATCH_KEY"] = dispatch_key
        env["FLAGOS_C2_COUNT_DIR"] = count_dir
        if ops:
            env["FLAGOS_A1_OPS"] = ops
        for op, var in COUNT_ENV.items():
            env[var] = str(Path(count_dir) / op)
    else:
        # 基线: 计数文件指向基线子目录——「基线零命中」由实测（文件缺席）
        # 记录, 非假设（审阅 2026-12-05 第 1 点）。
        base_dir = Path(count_dir) / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        for op, var in COUNT_ENV.items():
            env[var] = str(base_dir / op)
    cmd = [sys.executable, str(HERE / "_aten_runner.py"), str(out_json), model]
    subprocess.run(cmd, check=True, env=env, cwd=str(ROOT))
    return json.loads(Path(out_json).read_text())


def _count_value(op: str, payload) -> int | None:
    """返回单个算子分片的合法命中数；格式不合法时返回 ``None``。"""
    if not isinstance(payload, dict):
        return None
    if "hits" in payload:
        value = payload["hits"]
        return (value if isinstance(value, int) and not isinstance(value, bool)
                and value >= 0 else None)
    for key in COUNT_PAYLOAD_KEYS.get(op, (op,)):
        if key not in payload:
            continue
        value = payload[key]
        if (isinstance(value, int) and not isinstance(value, bool)
                and value >= 0):
            return value
        return None
    return None


def _identity_complete(runner_pid, worker_pids) -> bool:
    """双跑身份完整性（issue #72 复审边界）：runner 与 worker 都必需。

    仅有 worker PID、缺 runner PID 也视为不完整（此前只检查 worker）。
    """
    if runner_pid is None or str(runner_pid).strip() in ("", "None"):
        return False
    return isinstance(worker_pids, (list, tuple)) and len(worker_pids) > 0


def _agg_counts(count_dir: str) -> dict:
    """聚合计数文件为 {算子: 命中数}。

    两类文件来源（同一命中可能双写——模块级 ``op.pid`` 与 C2 counter
    ``op_hits.pid.json``）: 同算子两类并存时**以 C2 counter 为准**
    （带 run_id/阶段 hit_times, 是 harness 的权威口径; 相加会重复计数
    —— 2026-11-28 实证: ``_softmax_hits_*.json`` 曾因 .json 后缀未剥
    而整文件名入库, 且与模块级文件双计）。
    """
    counter: dict[str, int] = {}
    module: dict[str, int] = {}
    for p in glob.glob(str(Path(count_dir) / "*")):
        op = os.path.basename(p)
        if op.endswith(".json"):
            op = op[:-len(".json")]
        stem, dot, tail = op.rpartition(".")
        if dot and tail.isdigit():      # 计数文件带 pid 后缀 → 还原算子名
            op = stem
        match = re.match(r"(.+)_hits_\d+$", op)
        if match:
            op = match.group(1)
            target = counter
        else:
            target = module
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            value = _count_value(op, data)
            if value is not None:
                target[op] = target.get(op, 0) + value
        except (OSError, ValueError, TypeError):
            continue
    # counter 文件优先, 其未覆盖的算子回退模块级文件
    agg = dict(module)
    agg.update(counter)
    return agg


def _count_processes(count_dir: str) -> list[dict]:
    details = []
    for p in glob.glob(str(Path(count_dir) / "*")):
        name = os.path.basename(p)
        stem, dot, tail = name.rpartition(".")
        if not (dot and tail.isdigit()):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, ValueError, TypeError):
            continue
        value = _count_value(stem, payload)
        if value is None:
            continue
        details.append({"op": stem, "pid": int(tail),
                        "hits": value, "file": name})
    return sorted(details, key=lambda item: (item["op"], item["pid"]))


def _jsonl_evidence(path: str) -> tuple[list[dict], list[str]]:
    """严格读取 C2 JSONL；损坏行必须进入验收错误，不能静默丢弃。"""
    records: list[dict] = []
    errors: list[str] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return records, [f"consumer evidence unreadable: {exc}"]
    for lineno, line in enumerate(lines, 1):
        try:
            value = json.loads(line)
        except (ValueError, TypeError) as exc:
            errors.append(f"consumer evidence line {lineno}: {exc}")
            continue
        if not isinstance(value, dict):
            errors.append(
                f"consumer evidence line {lineno}: expected object")
            continue
        records.append(value)
    return records, errors


def _counter_evidence(count_dir: str) -> tuple[list[dict], list[str]]:
    """读取注入 counter 的 run_id/PID/命中时间证据。"""
    records: list[dict] = []
    errors: list[str] = []
    for path in sorted(Path(count_dir).glob("*_hits_*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            errors.append(f"counter evidence {path.name}: {exc}")
            continue
        if not isinstance(value, dict):
            errors.append(f"counter evidence {path.name}: expected object")
            continue
        value = dict(value)
        value["file"] = path.name
        records.append(value)
    return records, errors


def _sigmoid_environment(profile):
    """限制 P800 的设备和引擎参数只用于显式的 sigmoid 双跑。"""
    framework = profile.framework
    selected_devices = os.environ.get(
        "CUDA_VISIBLE_DEVICES", profile.visible_devices)
    selected_tp = int(os.environ.get(
        "FLAGOS_C2_TP",
        str(framework.get("tensor_parallel_size", 1))))
    logical_device = os.environ.get("FLAGOS_C2_LOGICAL_DEVICE", "cuda:0")
    seed = int(os.environ.get(
        "FLAGOS_C2_SEED", str(framework.get("seed", 0))))
    use_flaggems = os.environ.get(
        "FLAGOS_C2_USE_FLAGGEMS", os.environ.get("USE_FLAGGEMS", "0"))
    return {
        "CUDA_VISIBLE_DEVICES": selected_devices,
        "XPU_VISIBLE_DEVICES": os.environ.get(
            "XPU_VISIBLE_DEVICES", selected_devices),
        "A1_VLLM_TP": str(selected_tp),
        "A1_VLLM_EXECUTOR": str(framework.get(
            "distributed_executor_backend", "mp")),
        "A1_VLLM_SEED": str(seed),
        "USE_FLAGGEMS": use_flaggems,
        "FLAGOS_C2_LOGICAL_DEVICE": logical_device,
    }


def run_real_vllm(profile) -> dict:
    model = ensure_model()
    dispatch_key = os.environ.get("A1_DISPATCH_KEY", profile.dispatch_key)
    a1_ops = os.environ.get("FLAGOS_A1_OPS", "")
    ops = [item.strip() for item in a1_ops.split(",") if item.strip()]
    probe_ops = os.environ.get("A1_ENGINE_PROBE_OPS", "")
    sigmoid = "sigmoid" in ops
    common_env = _sigmoid_environment(profile) if sigmoid else {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        out_base = os.path.join(d, "base.json")
        out_inj = os.path.join(d, "inj.json")
        count_dir = os.path.join(d, "counts")
        count_dir_base = os.path.join(count_dir, "base")
        os.makedirs(count_dir_base, exist_ok=True)
        baseline_run_id = f"baseline-{uuid.uuid4().hex}"
        injected_run_id = f"injected-{uuid.uuid4().hex}"
        extra_env = dict(common_env)
        if probe_ops:
            # 引擎内定向消费探针: baseline/injected 同输入双跑, 输出由
            # 本函数逐位对照（覆盖引擎前向不自然消费的算子, 如 matmul）。
            # 两组都必须运行探针；探针不注册 A1，故基线组仅接收该变量。
            extra_env["A1_ENGINE_PROBE_OPS"] = probe_ops
            extra_env["A1_PROBE_DEVICE"] = os.environ.get(
                "A1_PROBE_DEVICE", "cuda:0")
        if sigmoid:
            extra_env["A1_SIGMOID_CONSUMER"] = "sampler_logits"
            extra_env["FLAGOS_A1_IMPL"] = os.environ.get(
                "FLAGOS_A1_IMPL", "triton")
            extra_env["A1_SIGMOID_EVIDENCE_FILE"] = os.path.join(
                count_dir, "sigmoid_consumer.jsonl")
        if profile.name.startswith("p800"):
            # P800 上 sdpa_math 走 vendor O/LSE + exact-P 实现（与 op 层交付一致）
            extra_env["A1_SDPA_MATH_IMPL"] = "p800"
            if "sdpa_math" in ops:
                # 真实引擎等价消费者: prefill 注意力 → A1 private math；
                # 证据 = 命中计数 + 概率图统计 JSONL + 梯度 probe。
                extra_env["A1_SDPA_CONSUMER"] = "prefill"
                extra_env["A1_SDPA_EVIDENCE_FILE"] = os.path.join(
                    count_dir, "sdpa_evidence.jsonl")
                extra_env["A1_SDPA_GRADPROBE"] = "1"
        baseline_env = dict(extra_env)
        if sigmoid:
            baseline_env.pop("FLAGOS_A1_IMPL")
            baseline_env["A1_SIGMOID_EVIDENCE_FILE"] = os.path.join(
                count_dir_base, "sigmoid_consumer.jsonl")
        base = _run(model, out_base, inject=False,
                    count_dir=count_dir,
                    dispatch_key=dispatch_key,
                    run_id=baseline_run_id, extra_env=baseline_env)
        inj = _run(model, out_inj, inject=True,
                   count_dir=count_dir, dispatch_key=dispatch_key,
                   run_id=injected_run_id, extra_env=extra_env, ops=a1_ops)
        counts = _agg_counts(count_dir)
        baseline_counts = _agg_counts(count_dir_base)
        count_processes = _count_processes(count_dir)
        if sigmoid:
            counter_records, counter_errors = _counter_evidence(count_dir)
            sigmoid_consumer, consumer_errors = _jsonl_evidence(
                os.path.join(count_dir, "sigmoid_consumer.jsonl"))
            baseline_counters, baseline_counter_errors = _counter_evidence(
                count_dir_base)
            baseline_consumers, baseline_consumer_errors = _jsonl_evidence(
                os.path.join(count_dir_base, "sigmoid_consumer.jsonl"))
        else:
            counter_records, counter_errors = [], []
            sigmoid_consumer, consumer_errors = [], []
            baseline_counters, baseline_counter_errors = [], []
            baseline_consumers, baseline_consumer_errors = [], []
        sdpa = _agg_sdpa_evidence(count_dir, inj)
        # 原始命中记录（按 PID 拆分, 含 hit_times——评审 2026-11-30:
        # 生成/探针窗口分开归因; 原始记录随证据归档）
        hit_records = []
        for p in sorted(glob.glob(str(Path(count_dir) / "*_hits_*.json"))):
            try:
                rec = json.loads(Path(p).read_text())
                hit_records.append({
                    "op": rec.get("op"),
                    "pid": rec.get("pid"),
                    "ppid": rec.get("ppid"),
                    "hits": rec.get("hits"),
                    "hit_times": rec.get("hit_times"),
                })
            except (OSError, ValueError):
                continue
        # 计数文件清单必须在临时目录释放前采集（复审 #72：此前在
        # TemporaryDirectory 退出后 glob，真机 JSON 的清单恒为空）。
        baseline_count_files = sorted(
            os.path.basename(p) for p in
            glob.glob(str(Path(count_dir) / "base" / "*")))
        injected_count_files = sorted(
            os.path.basename(p) for p in
            glob.glob(str(Path(count_dir) / "*"))
            if os.path.basename(p) != "base")

    match = base["output_token_ids"] == inj["output_token_ids"]
    probe = None
    if probe_ops:
        probe_base = base.get("probe") or {}
        probe_inj = inj.get("probe") or {}
        probe = {
            "ops": [x.strip() for x in probe_ops.split(",") if x.strip()],
            "bitwise_match": {
                k: (isinstance(probe_base.get(k), list)
                    and probe_base.get(k) == probe_inj.get(k))
                for k in probe_base
            },
            "baseline": probe_base,
            "injected": probe_inj,
        }
        probe["all_match"] = all(probe["bitwise_match"].values())
    total = sum(v for k, v in counts.items() if "." not in k
                and not k.count("_hits_"))
    tokens_base = base.get("output_token_ids")
    tokens_inj = inj.get("output_token_ids")
    window = inj.get("generate_window")
    runner_pid = inj.get("runner_pid")
    worker_pids = sorted({rec.get("pid") for rec in hit_records
                          if rec.get("pid") is not None
                          and str(rec.get("pid")) != str(runner_pid)})

    def _tokens_valid(tokens):
        return (isinstance(tokens, list) and len(tokens) > 0
                and all(isinstance(t, list) and len(t) > 0
                        and all(isinstance(x, int) for x in t)
                        for t in tokens))

    evidence = {
        "baseline_ran": bool(base),
        "injected_ran": bool(inj),
        "tokens_nonempty": (_tokens_valid(tokens_base)
                            and _tokens_valid(tokens_inj)),
        "generate_window_valid": (isinstance(window, list)
                                  and len(window) == 2
                                  and None not in window
                                  and window[1] > window[0]),
        "runner_pid": runner_pid,
        "worker_pids": worker_pids,
        "worker_identity_complete": _identity_complete(runner_pid,
                                                       worker_pids),
        "baseline_counts_empty": not baseline_counts,
        "baseline_count_files": baseline_count_files,
        "injected_count_files": injected_count_files,
        "probe_baseline_present": bool(probe and
                                       probe.get("baseline")),
        "probe_injected_present": bool(probe and
                                       probe.get("injected")),
        "a1_ops_requested": a1_ops,
        "registered_ops": sorted(counts),
    }
    evidence["complete"] = all((
        evidence["baseline_ran"], evidence["injected_ran"],
        evidence["tokens_nonempty"], evidence["generate_window_valid"],
        evidence["worker_identity_complete"],
        evidence["baseline_counts_empty"],
    )) and (not probe_ops or (evidence["probe_baseline_present"]
                              and evidence["probe_injected_present"]))
    # 基线实测计数: 与注入侧 counter 分列; 基线命中 > 0 = 注入泄漏
    # → 验收失败（审阅 2026-12-05 第 1 点: 空字典也通过的测试检不出泄漏;
    # ok 门同时经 evidence.complete 的 baseline_counts_empty 生效）
    base_contaminated = any(
        isinstance(v, (int, float)) and v > 0 for v in baseline_counts.values())
    return {
        "ok": bool(match and total > 0 and evidence["complete"]
                   and not base_contaminated),
        "c2_ok": bool(match and total > 0 and evidence["complete"]
                      and not base_contaminated),
        "evidence": evidence,
        "baseline_counts": baseline_counts,
        "baseline_zero_injection": not base_contaminated,
        "injected_counts": counts,
        "engine": "vllm",
        "profile": profile.name,
        "model": model,
        "output_match": match,
        "baseline_output_token_ids": base["output_token_ids"],
        "injected_output_token_ids": inj["output_token_ids"],
        "counts": counts,
        "count_processes": count_processes,
        "total_calls": total,
        "runner_pids": {"baseline": base.get("runner_pid"),
                        "injected": inj.get("runner_pid")},
        "runs": {"baseline": base, "injected": inj},
        "sigmoid_consumer": sigmoid_consumer,
        "sigmoid_consumer_errors": consumer_errors,
        "sigmoid_counter_records": counter_records,
        "sigmoid_counter_errors": counter_errors,
        "baseline_counter_records": baseline_counters,
        "baseline_counter_errors": baseline_counter_errors,
        "baseline_consumer_records": baseline_consumers,
        "baseline_consumer_errors": baseline_consumer_errors,
        "probe": probe,
        # 双跑原始 token（评审 2026-11-30: 原始 token 随证据归档）
        "tokens": {"baseline": tokens_base, "injected": tokens_inj},
        # 生成窗口 + runner pid + 按 PID 拆分的原始命中记录
        "generate_window": window,
        "runner_pid": runner_pid,
        "hit_records": hit_records,
        "runtime_config": {
            "visible_devices": common_env["CUDA_VISIBLE_DEVICES"],
            "tensor_parallel_size": int(common_env["A1_VLLM_TP"]),
            "logical_device": common_env["FLAGOS_C2_LOGICAL_DEVICE"],
            "seed": int(common_env["A1_VLLM_SEED"]),
            "use_flaggems": common_env["USE_FLAGGEMS"],
            "distributed_executor_backend": common_env["A1_VLLM_EXECUTOR"],
        } if sigmoid else {},
        "sdpa": sdpa,
        "latency_s": {"base": base.get("latency_s"),
                      "inj": inj.get("latency_s")},
    }


def _agg_sdpa_evidence(count_dir: str, inj: dict) -> dict:
    """汇 sdpa_math 消费/概率图证据 + 注入运行的梯度 probe 结果。"""
    path = Path(count_dir) / "sdpa_evidence.jsonl"
    sdpa: dict = {}
    if path.is_file():
        import json as _json
        recs = []
        for line in path.read_text().splitlines():
            try:
                recs.append(_json.loads(line))
            except ValueError:
                continue
        consumed = [r for r in recs if r.get("type") == "consume"]
        fallbacks = [r for r in recs if r.get("type") == "fallback"]
        sdpa["consumer"] = "vllm_prefill_attention"
        sdpa["calls"] = len(consumed)
        sdpa["fallbacks"] = len(fallbacks)
        sdpa["fallback_reasons"] = sorted(
            {r.get("reason", "?") for r in fallbacks})
        if consumed:
            sdpa["prob_sample"] = consumed[0]
    if isinstance(inj.get("sdpa_grad"), dict):
        sdpa["grad"] = inj["sdpa_grad"]
    return sdpa
