#!/usr/bin/env python3
"""MLU590 sdpa_math C2 prefill evidence via real vLLM LLM.generate.

Two independent processes: same dense ATen MATH path, without/with A1.
Only ordinary causal prefill is replaced; decode and KV writes remain native.
Unsupported vendor interfaces fail closed. No model download or source edits.
V5: same-path baseline/injected, worker zero-injection and per-call A1 audits.
Writes compact C2 JSON plus full per-process evidence.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
from datetime import date
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import uuid

MATH_OP = 'aten::_scaled_dot_product_attention_math'
VERSION = 'v5-same-math-tmo'
MODES = ('baseline', 'inject')
_LIBS = None
_PATCHED = False
_DISPATCH_KEYS = ("PrivateUse1", "AutogradPrivateUse1")


def _json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def _phase():
    path = Path(os.environ['MLU590_C2_DIR']) / 'phase'
    return path.read_text().strip() if path.exists() else 'init'


def _event(kind, **fields):
    folder = Path(os.environ['MLU590_C2_DIR'])
    phase = _phase()
    with (folder / f'events.{os.getpid()}.jsonl').open('a') as f:
        f.write(json.dumps(dict(kind=kind, phase=phase, pid=os.getpid(),
                                run_id=os.environ['MLU590_C2_RUN_ID'], **fields)) + '\n')


def _offsets(x):
    return [int(v) for v in x.detach().cpu().tolist()]


def _counter_path():
    return Path(f"{os.environ['A1_SDPA_MATH_COUNT_FILE']}.{os.getpid()}")


def _file_hits():
    data = json.loads(_counter_path().read_text())
    n = data[MATH_OP]
    if type(n) is not int or n < 0:
        raise RuntimeError('invalid A1 hit counter')
    return n


def _dispatch_rows(torch):
    # Compare both keys: inference_mode can bypass AutogradPrivateUse1.
    table = torch._C._dispatch_dump_table(MATH_OP)
    rows = {key: next((line.strip() for line in table.splitlines()
                       if line.startswith(key + ':')), None)
            for key in _DISPATCH_KEYS}
    if any(row is None for row in rows.values()):
        raise RuntimeError(f'incomplete dispatcher table: {rows}')
    return rows


def _flagos_register_loaded():
    # Check the actual imported module(s), including a standalone import.
    for name, mod in list(sys.modules.items()):
        if name == 'ops.sdpa_math.register':
            return True
        path = vars(mod).get('__file__') if hasattr(mod, '__dict__') else None
        if isinstance(path, str) and path.replace(os.sep, '/').endswith('/sdpa_math/register.py'):
            return True
    return False


def _install():
    """Called at interpreter startup, including spawned EngineCore/Worker."""
    global _LIBS, _PATCHED
    if _PATCHED:
        return
    mode = os.environ['MLU590_C2_MODE']
    if mode not in MODES:
        raise RuntimeError(f'unknown C2 mode: {mode}')
    import torch
    import torch_mlu  # noqa: F401
    if not torch.mlu.is_available():
        raise RuntimeError('MLU unavailable')
    # vllm-v0.25.1+mlu0.16.0.pt212: the ordinary TMO path passes dense
    # prefill Q/K/V to _mlu_ops.flash_attention AFTER storing the KV cache.
    backend = importlib.import_module('vllm_mlu.v1.attention.backends.tmo_flash_attn')
    cls = backend.TMOFlashAttentionImpl
    ops = backend.mlu_ops
    original_forward = cls.forward
    original_flash = ops.flash_attention
    # All participating processes start with an explicit zero counter file. Never
    # overwrite an existing file: that could erase evidence of earlier hits.
    with _counter_path().open('x') as f:
        json.dump({MATH_OP: 0}, f)
    before = _dispatch_rows(torch)
    if _flagos_register_loaded():
        raise RuntimeError('FlagOS sdpa_math register module loaded before test registration')
    counter = {'n': 0}
    # Register exactly the requested implementation; do not use impl=None/torch.
    if mode == 'inject':
        from ops.sdpa_math import register as reg
        from ops.sdpa_math.kernel.mlu590_fast_level import sdpa_math_mlu590_fast
        if reg._IMPLS.get('mlu590') is not sdpa_math_mlu590_fast:
            raise RuntimeError('register._IMPLS[mlu590] is not the requested kernel')
        _LIBS = reg.register_a1('AutogradPrivateUse1', counter=counter, impl='mlu590')
    after = _dispatch_rows(torch)
    registered = _LIBS is not None
    if mode == 'inject':
        if not registered or any(before[key] == after[key] for key in _DISPATCH_KEYS):
            raise RuntimeError('expected both MLU A1 dispatcher keys to change')
    elif registered or before != after or _flagos_register_loaded():
        raise RuntimeError('unexpected baseline registration')
    _event('registration_audit', mode=mode, registered_by_script=registered,
           before=before, after=after, counter_initialized=_file_hits() == 0,
           counter_file=str(_counter_path()),
           flagos_register_loaded=_flagos_register_loaded())

    audited_phases = set()

    def audit_prefill():
        # Log once per actual business phase, after a successful attention call.
        # This proves the worker was active even when its A1 count stays zero.
        phase = _phase()
        if phase in audited_phases or phase in ('init', 'finished'):
            return
        rows = _dispatch_rows(torch)
        n = _file_hits()
        loaded = _flagos_register_loaded()
        if rows != after:
            raise RuntimeError('dispatcher changed after initialization')
        if mode != 'inject' and (n != 0 or loaded or _LIBS is not None):
            raise RuntimeError('baseline unexpectedly used FlagOS A1')
        if mode == 'inject' and (not loaded or n != counter['n'] or n <= 0):
            raise RuntimeError('injected worker counter mismatch')
        _event('worker_prefill_audit', mode=mode, dispatch_rows=rows,
               registered_by_script=_LIBS is not None,
               flagos_register_loaded=loaded, a1_hits=n)
        audited_phases.add(phase)

    from contextvars import ContextVar
    in_prefill = ContextVar('flagos_mlu590_prefill', default=False)
    import inspect
    signature = inspect.signature(original_forward)
    if 'attn_metadata' not in signature.parameters:
        raise RuntimeError(f'unsupported MLU forward signature: {signature}')

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        metadata = bound.arguments['attn_metadata']
        if metadata is None:
            return original_forward(self, *args, **kwargs)
        mode_obj = getattr(metadata, 'infer_mode', None)
        if mode_obj is None or not hasattr(mode_obj, 'is_prefill_only'):
            raise RuntimeError('unsupported MLU attention metadata: infer_mode missing')
        flag = mode_obj.is_prefill_only
        if not isinstance(flag, bool):
            raise RuntimeError('unexpected infer_mode.is_prefill_only type')
        if flag and getattr(self, 'kv_cache_dtype', None) != 'auto':
            raise RuntimeError('only non-quantized KV cache supported in this C2 test')
        token = in_prefill.set(flag)
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            in_prefill.reset(token)

    @functools.wraps(original_flash)
    def flash(*args, **kwargs):
        if not in_prefill.get():
            return original_flash(*args, **kwargs)
        required = {'q', 'k', 'v', 'out', 'cu_seq_lens_q', 'cu_seq_lens_kv',
                    'softmax_scale', 'is_causal'}
        if args or not required <= kwargs.keys():
            raise RuntimeError('unsupported MLU flash_attention call signature')
        q, k, v, out = (kwargs[x] for x in ('q', 'k', 'v', 'out'))
        if (q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or out.shape != q.shape
                or k.shape != v.shape or q.shape[0] != k.shape[0]
                or q.shape[-1] != k.shape[-1] or q.shape[1] % k.shape[1]
                or q.device.type != 'mlu' or k.device != q.device or v.device != q.device
                or q.dtype not in (torch.float16, torch.bfloat16)
                or k.dtype != q.dtype or v.dtype != q.dtype):
            raise RuntimeError('unsupported prefill Q/K/V geometry or dtype')
        if (not kwargs['is_causal'] or kwargs.get('alibi_slope') is not None
                or kwargs.get('attn_bias') is not None or kwargs.get('return_lse', False)
                or kwargs.get('window_size_left', -1) != -1
                or kwargs.get('window_size_right', -1) not in (-1, 0)):
            raise RuntimeError('unsupported mask/window/LSE contract')
        # These arguments are present in the installed TMO backend. Only
        # unquantized dense attention with no attention sinks is in scope.
        if kwargs.get('sink') is not None:
            raise RuntimeError('attention sinks are not supported')
        for name, tensor in (('q_quant_dtype', q), ('k_quant_dtype', k),
                             ('v_quant_dtype', v)):
            if kwargs.get(name) not in (None, 'auto', tensor.dtype):
                raise RuntimeError(f'unsupported quantization: {name}={kwargs[name]!r}')
        # scale_dtype describes the unused quantization scale in this
        # unquantized path. compute_dtype is recorded, not a math-op argument.
        allowed = required | {'alibi_slope', 'attn_bias', 'return_lse',
                              'window_size_left', 'window_size_right', 'compute_dtype',
                              'max_seq_len_q', 'max_seq_len_kv',
                              'q_quant_dtype', 'k_quant_dtype', 'v_quant_dtype',
                              'scale_dtype', 'sink'}
        if kwargs.keys() - allowed:
            raise RuntimeError(f'unreviewed flash_attention arguments: {kwargs.keys() - allowed}')
        qo, ko = _offsets(kwargs['cu_seq_lens_q']), _offsets(kwargs['cu_seq_lens_kv'])
        if (qo != ko or len(qo) < 2 or qo[0] != 0 or qo[-1] != q.shape[0]
                or any(a >= b for a, b in zip(qo, qo[1:]))):
            raise RuntimeError('only non-cached, non-chunked causal prefill supported')
        for a, b in zip(qo, qo[1:]):
            qb, kb, vb = [x[a:b].transpose(0, 1).unsqueeze(0).contiguous()
                          for x in (q, k, v)]
            count_before = counter['n']
            file_before = _file_hits()
            result, _ = torch.ops.aten._scaled_dot_product_attention_math.default(
                qb, kb, vb, None, 0.0, True, None,
                scale=float(kwargs['softmax_scale']), enable_gqa=qb.shape[1] != kb.shape[1])
            out[a:b].copy_(result.squeeze(0).transpose(0, 1))
            delta = counter['n'] - count_before
            file_delta = _file_hits() - file_before
            if delta != (1 if mode == 'inject' else 0) or file_delta != delta:
                raise RuntimeError(f'unexpected A1 counter delta: {delta}')
            audit_prefill()
            _event('prefill_math', a1_delta=delta, file_delta=file_delta, sq=b-a, skv=b-a, hq=qb.shape[1],
                   hkv=kb.shape[1], dtype=str(q.dtype),
                   backend='TMOFlashAttentionImpl',
                   native_compute_dtype=str(kwargs.get('compute_dtype')))
        return None  # Native prefill caller consumes the supplied out buffer.

    # The alternative batch-invariant implementation consumes paged K/V
    # and overrides forward. Do not silently treat it as the dense TMO path.
    consistency = importlib.import_module(
        'vllm_mlu.v1.attention.backends.flash_attn')
    consistency_cls = consistency.MLUFlashAttentionImpl
    consistency_forward = consistency_cls.forward
    consistency_sig = inspect.signature(consistency_forward)

    @functools.wraps(consistency_forward)
    def unsupported_consistency(self, *args, **kwargs):
        bound = consistency_sig.bind(self, *args, **kwargs)
        metadata = bound.arguments.get('attn_metadata')
        if metadata is not None:
            raise RuntimeError(
                'active backend is MLUFlashAttentionImpl (batch-invariant paged KV); '
                'this C2 test requires the dense TMOFlashAttentionImpl path')
        return consistency_forward(self, *args, **kwargs)

    consistency_cls.forward = unsupported_consistency
    cls.forward = forward
    ops.flash_attention = flash
    _PATCHED = True
    _event('installed', backend=backend.__file__, signature=str(signature), mode=mode)


def _child(config):
    import torch
    import torch_mlu  # noqa: F401
    import vllm
    from vllm import LLM, SamplingParams
    if not torch.mlu.is_available():
        raise RuntimeError('MLU unavailable')
    if not _PATCHED:
        _install()
    folder = Path(os.environ['MLU590_C2_DIR'])
    llm = LLM(model=config['model'], dtype=config['dtype'], enforce_eager=True,
              tensor_parallel_size=1, max_model_len=config['max_model_len'],
              max_num_batched_tokens=config['max_model_len'], max_num_seqs=1,
              gpu_memory_utilization=config['gpu_util'], seed=config['seed'],
              enable_prefix_caching=False, enable_chunked_prefill=False)
    params = SamplingParams(temperature=0.0, max_tokens=config['max_tokens'],
                            seed=config['seed'], ignore_eos=True, detokenize=False)
    prompts = [{'prompt_token_ids': x} for x in config['prompt_ids']]
    def generate(phase):
        (folder / 'phase').write_text(phase)
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        tokens = [list(o.outputs[0].token_ids) for o in outputs]
        if len(tokens) != len(prompts) or any(len(t) != config['max_tokens'] for t in tokens):
            raise RuntimeError('unexpected generated token count')
        return {'phase': phase, 'elapsed_s': elapsed, 'token_ids': tokens,
                'prompt_token_ids': [list(o.prompt_token_ids) for o in outputs]}
    correctness = generate('correctness')
    for i in range(config['warmup']):
        generate(f'warmup_{i}')
    measured = [generate(f'measured_{i}') for i in range(config['repeats'])]
    (folder / 'phase').write_text('finished')
    _json(folder / 'result.json', {'pid': os.getpid(), 'torch': str(torch.__version__),
          'torch_mlu': str(getattr(torch_mlu, '__version__', 'unknown')),
          'vllm': str(vllm.__version__), 'vllm_file': vllm.__file__,
          'device': torch.mlu.get_device_name(0), 'correctness': correctness,
          'measured': measured, 'median_s': statistics.median(x['elapsed_s'] for x in measured)})


def _read_events(folder):
    events = []
    for p in sorted(folder.glob('events.*.jsonl')):
        events.extend(json.loads(line) for line in p.read_text().splitlines())
    return events


def _run(mode, args, root, run_dir):
    folder = run_dir / mode
    folder.mkdir()
    env = os.environ.copy()
    for name in ('FLAGOS_A1_ATEN_INJECT', 'FLAGOS_A1_OPS', 'FLAGOS_SDPA_MATH_ATTN',
                 'FLAGOS_C2_SDPA_MATH_INJECT', 'FLAGOS_C2_FORCE_MATH_PATH',
                 'FLAGOS_TEMPLATES_A1_INJECT', 'A1_SDPA_MATH_COUNT_FILE',
                 'FLAGOS_C2_COUNT_DIR', 'FLAGOS_C2_EMB_INJECT'):
        env.pop(name, None)
    env.update(MLU590_C2_MODE=mode, MLU590_C2_DIR=str(folder),
               MLU590_C2_RUN_ID=run_dir.name, MLU590_C2_SCRIPT=str(Path(__file__).resolve()),
               VLLM_WORKER_MULTIPROC_METHOD='spawn')
    env['A1_SDPA_MATH_COUNT_FILE'] = str(folder / 'aten_hits')
    env['PYTHONPATH'] = os.pathsep.join([str(run_dir / 'injection'), str(root)] +
                                      ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    cfg = vars(args).copy()
    cfg.update(mode=mode, model=str(Path(args.model).resolve()), out=str(args.out))
    _json(folder / 'config.json', cfg)
    print(f'[{mode}] real LLM.generate ... (logs: {folder})', flush=True)
    with (folder / 'stdout.log').open('w') as stdout, (folder / 'stderr.log').open('w') as stderr:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--child',
                                 str(folder / 'config.json')], env=env, stdout=stdout,
                                stderr=stderr, timeout=args.timeout)
    if result.returncode or not (folder / 'result.json').is_file():
        raise RuntimeError(f'{mode} failed ({result.returncode}); see {folder}/stderr.log')
    data = json.loads((folder / 'result.json').read_text())
    data['events'] = _read_events(folder)
    if list(folder.glob('startup_error.*')):
        raise RuntimeError(f'{mode} startup injection failed; see {folder}/startup_error.*')
    counts = {}
    for p in sorted(folder.glob('aten_hits.*')):
        n = json.loads(p.read_text())[MATH_OP]
        if type(n) is not int or n < 0:
            raise RuntimeError(f'invalid counter: {p}')
        counts[p.name.rsplit('.', 1)[-1]] = n
    data['aten_hits_by_pid'] = counts
    return data


# The bridge is scoped to this test run. Its module name is reused by __main__
# below, preserving Library references in the parent as well as spawn workers.
_BRIDGE = '''import importlib.util, os, sys, traceback
from pathlib import Path
if os.environ.get("MLU590_C2_MODE") in ("baseline", "inject"):
    try:
        spec = importlib.util.spec_from_file_location("_flagos_mlu590_c2", os.environ["MLU590_C2_SCRIPT"])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        mod._install()
    except Exception:
        Path(os.environ["MLU590_C2_DIR"], f"startup_error.{os.getpid()}").write_text(traceback.format_exc())
'''


def _validate(runs, ids, warmup, repeats, run_id):
    base, inj = (runs[m] for m in MODES)
    expected = ['correctness'] + [f'warmup_{i}' for i in range(warmup)] + [f'measured_{i}' for i in range(repeats)]

    def events(data, kind, phase=None):
        return [e for e in data['events'] if e['kind'] == kind
                and e['run_id'] == run_id and (phase is None or e['phase'] == phase)]

    def hits(data, phase):
        return events(data, 'prefill_math', phase)

    def audit(data, mode, delta):
        counts = data['aten_hits_by_pid']
        regs = events(data, 'registration_audit')
        rows = {}
        if not regs or not counts or set(counts) != {str(e['pid']) for e in regs}:
            return False, rows
        for r in regs:
            pid = r['pid']
            if pid in rows or r['mode'] != mode or not r['counter_initialized']:
                return False, rows
            if r['registered_by_script'] != bool(delta) or r['flagos_register_loaded'] != bool(delta):
                return False, rows
            if any((r['before'][k] != r['after'][k]) != bool(delta) for k in _DISPATCH_KEYS):
                return False, rows
            rows[pid] = r
        for phase in expected:
            hs = hits(data, phase)
            obs = events(data, 'worker_prefill_audit', phase)
            if not hs or not obs or any(e['pid'] == data['pid'] for e in hs):
                return False, rows
            if {e['pid'] for e in hs} != {e['pid'] for e in obs}:
                return False, rows
            for e in obs:
                r = rows.get(e['pid'])
                if (r is None or e['mode'] != mode or e['dispatch_rows'] != r['after']
                        or e['registered_by_script'] != bool(delta)
                        or e['flagos_register_loaded'] != bool(delta)
                        or (e['a1_hits'] > 0 if delta == 0 else e['a1_hits'] <= 0)
                        or e['a1_hits'] > counts[str(e['pid'])]):
                    return False, rows
            if any(e.get('a1_delta') != delta or e.get('file_delta') != delta for e in hs):
                return False, rows
        # All successful calls (including warmup) must reconcile to disk counts.
        all_hits = events(data, 'prefill_math')
        if any(e['phase'] not in expected or str(e['pid']) not in counts for e in all_hits):
            return False, rows
        if any(n != sum(e['a1_delta'] for e in all_hits if str(e['pid']) == pid)
               for pid, n in counts.items()):
            return False, rows
        return True, rows

    base_ok, base_regs = audit(base, 'baseline', 0)
    inj_ok, inj_regs = audit(inj, 'inject', 1)
    native_rows = [r['before'] for r in base_regs.values()]
    dispatch_ok = bool(base_ok and inj_ok and native_rows
        and all(r == native_rows[0] for r in native_rows)
        and all(r['before'] == native_rows[0] for r in inj_regs.values()))
    def geometry(data, phase):
        return sorted((e['sq'], e['skv'], e['hq'], e['hkv'], e['dtype']) for e in hits(data, phase))
    results = [r for data in (base, inj) for r in [data['correctness'], *data['measured']]]
    enough = len(base['measured']) == len(inj['measured']) == repeats
    same_outputs = enough and all(r['token_ids'] == base['correctness']['token_ids'] for r in results)
    totals = {m: sum(runs[m]['aten_hits_by_pid'].values()) for m in MODES}
    phase_counts = {m: {p: sum(e['a1_delta'] for e in hits(runs[m], p)) for p in expected} for m in MODES}
    checks = {
        'baseline_worker_observed': all(hits(base, p) for p in expected),
        'baseline_zero_injection': base_ok and totals['baseline'] == 0,
        'math_hits_gt_0': totals['inject'] > 0,
        'injected_worker_business_phase_hits': inj_ok and all(phase_counts['inject'][p] > 0 for p in expected),
        'dispatcher_native_baseline_and_injected_changed': dispatch_ok,
        'same_prompts': enough and all(r['prompt_token_ids'] == ids for r in results),
        'same_path_geometry_each_phase': all(bool(geometry(base, p)) and geometry(base, p) == geometry(inj, p) for p in expected),
        'output_tokens_match': same_outputs,
    }
    ratio = inj['median_s'] / base['median_s']
    return checks, {'injection_hits': totals, 'business_phase_a1_hits': phase_counts,
                    'performance': {'inject_over_baseline_math': ratio, 'speedup': 1/ratio,
                                    'gate': 'not_required', 'baseline_median_s': base['median_s'],
                                    'injected_median_s': inj['median_s']}}


def _compact(evidence, args, root, run_dir):
    # Keep the thead report shape; link back to unabridged audit records.
    try:
        commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    obj = {k: evidence[k] for k in ('op','profile','consumer_type','tier','dispatch_key','platform','scope','impl','run_id','script_version','script_sha256','status')}
    obj.update(model=str(Path(args.model).resolve()), model_impl='auto (vLLM default)',
        explicit_path='TMOFlashAttentionImpl.forward -> dense prefill mlu_ops.flash_attention adapter -> aten::_scaled_dot_product_attention_math -> A1 mlu590 in inject only',
        baseline_path='same dense MATH adapter without A1',
        prompt_ids=args.prompt_ids[0] if len(args.prompt_ids)==1 else args.prompt_ids,
        max_tokens=args.max_tokens, seed=args.seed, dtype=args.dtype, warmup=args.warmup,
        repeats=args.repeats, date=date.today().isoformat(), commit_hint=commit,
        full_evidence='evidence.json', timing='median blocking LLM.generate, includes instrumentation')
    for mode, label in (('baseline','baseline'), ('inject','injected')):
        d = evidence['runs'].get(mode)
        if d is None:
            continue
        count = sum(d['aten_hits_by_pid'].values())
        obj[label] = {'token_ids': d['correctness']['token_ids'],
            'prompt_token_ids': d['correctness']['prompt_token_ids'],
            'aten_hits': {MATH_OP: count}, 'elapsed_s': d['median_s'],
            'aten_hits_by_pid': d['aten_hits_by_pid'],
            'count_shards': sorted(str(p.relative_to(run_dir)) for p in (run_dir/mode).glob('aten_hits.*'))}
    for k in ('assertions','injection_hits','business_phase_a1_hits','performance','error'):
        if k in evidence:
            obj[k] = evidence[k]
    return obj


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--child':
        mod = sys.modules.get('_flagos_mlu590_c2')
        if mod is None or not mod._PATCHED:
            raise RuntimeError('C2 startup hook missing or failed; inspect startup_error.*')
        mod._child(json.loads(Path(sys.argv[2]).read_text()))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version', action='version', version=VERSION)
    ap.add_argument('--profile', default='cambricon', help='evidence label, not a device YAML lookup')
    ap.add_argument('--model', required=True, help='local HF model directory')
    ap.add_argument('--prompt-ids', default='[1,5,6,7]', help='JSON token IDs or list of lists')
    ap.add_argument('--max-tokens', type=int, default=8)
    ap.add_argument('--seed', type=int, default=20260823)
    ap.add_argument('--dtype', choices=['float16', 'bfloat16'], default='float16')
    ap.add_argument('--gpu-util', type=float, default=0.35)
    ap.add_argument('--max-model-len', type=int, default=256)
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--mode', choices=['accept', 'collect'], default='accept')
    ap.add_argument('--out', type=Path, default=Path('ops/sdpa_math/reports/c2_mlu590'))
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[3]
    if not (root / 'ops/sdpa_math/register.py').is_file():
        ap.error('place this file in ops/sdpa_math/script/ inside FlagOS-OP')
    if not Path(args.model).is_dir():
        ap.error('--model must point to a local model directory')
    ids = json.loads(args.prompt_ids)
    if isinstance(ids, list) and ids and type(ids[0]) is int:
        ids = [ids]
    if (not isinstance(ids, list) or not ids or any(not isinstance(x, list) or len(x) < 2
            or any(type(t) is not int or t < 0 for t in x) for x in ids)):
        ap.error('prompt IDs must contain at least two nonnegative integer IDs per prompt')
    args.prompt_ids = ids
    if (args.max_tokens < 1 or args.repeats < 1 or args.warmup < 0 or args.timeout < 1
            or not 0 < args.gpu_util < 1
            or max(map(len, ids)) + args.max_tokens > args.max_model_len):
        ap.error('invalid generation/benchmark configuration')
    print(f'C2 script={VERSION} sha256={hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}', flush=True)
    run_dir = args.out.resolve() / ('run_' + uuid.uuid4().hex)
    (run_dir / 'injection').mkdir(parents=True)
    (run_dir / 'injection/sitecustomize.py').write_text(_BRIDGE)
    evidence = {'op': 'sdpa_math', 'platform': 'mlu590', 'tier': 'C2',
                'scope': 'ordinary causal prefill only; decode and cache management native',
                'consumer_type': 'vllm-enginecore', 'dispatch_key': 'AutogradPrivateUse1',
                'evidence_version': 5, 'script_version': VERSION,
                'profile': args.profile, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'impl': 'mlu590', 'run_id': run_dir.name, 'runs': {},
                'timing': 'blocking LLM.generate wall time; includes instrumentation',
                'status': 'FAIL'}
    try:
        for mode in MODES:
            evidence['runs'][mode] = _run(mode, args, root, run_dir)
        checks, details = _validate(evidence['runs'], ids, args.warmup,
                                    args.repeats, run_dir.name)
        evidence.update(assertions=checks, **details,
                        status='PASS' if all(checks.values()) else 'FAIL')
    except Exception as exc:
        evidence['error'] = repr(exc)
        print(f'ERROR: {exc}', file=sys.stderr)
    finally:
        _json(run_dir / 'evidence.json', evidence)
        _json(run_dir / 'e2e_vllm_c2_mlu590.json', _compact(evidence, args, root, run_dir))
        print(f"status={evidence['status']} out={run_dir / 'evidence.json'}")
    return 0 if evidence['status']=='PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
