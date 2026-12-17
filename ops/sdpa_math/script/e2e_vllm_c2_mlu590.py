#!/usr/bin/env python3
"""MLU590 sdpa_math C2 prefill evidence via real vLLM LLM.generate.

Two independent processes: same dense ATen MATH path, without/with A1.
Only ordinary causal prefill is replaced; decode and KV writes remain native.
Unsupported vendor interfaces fail closed. No model download or source edits.
V6: seal process counters and events together. Replay with --verify RUN_DIR
using the archived script, without importing torch, torch_mlu or vLLM.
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
import zipfile

MATH_OP = 'aten::_scaled_dot_product_attention_math'
VERSION = 'v6-same-math-audit'
SUMMARY = 'e2e_vllm_c2_mlu590.json'
SCRIPT_COPY = 'collector.py.txt'
MODES = ('baseline', 'inject')
_LIBS = None
_PATCHED = False
_DISPATCH_KEYS = ("PrivateUse1", "AutogradPrivateUse1")


def _json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                          encoding='utf-8')


def _source(root):
    """Require the executed bytes to match the recorded commit, including LF."""
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args])

    commit = git('rev-parse', 'HEAD').decode().strip()
    script = Path(__file__).resolve()
    rel = script.relative_to(root).as_posix()
    raw = script.read_bytes()
    if git('show', f'{commit}:{rel}') != raw:
        raise RuntimeError('collector differs from HEAD; check Git commit and line endings')
    if git('status', '--porcelain', '--untracked-files=no'):
        raise RuntimeError('tracked files changed; run on a clean checkout')
    return dict(commit=commit, script_path=rel, tracked_clean=True,
                script_sha256=hashlib.sha256(raw).hexdigest())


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
        op_dir = Path(__file__).resolve().parents[1]
        if (Path(reg.__file__).resolve() != op_dir / 'register.py'
                or Path(sdpa_math_mlu590_fast.__code__.co_filename).resolve()
                != op_dir / 'kernel/mlu590_fast_level.py'):
            raise RuntimeError('MLU implementation imported from a different checkout')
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
           ppid=os.getppid(), executable=sys.executable,
           launch_kind=_launch_kind(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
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
    warmups = [generate(f'warmup_{i}') for i in range(config['warmup'])]
    measured = [generate(f'measured_{i}') for i in range(config['repeats'])]
    (folder / 'phase').write_text('finished')
    _json(folder / 'result.json', {'pid': os.getpid(), 'torch': str(torch.__version__),
          'torch_mlu': str(getattr(torch_mlu, '__version__', 'unknown')),
          'vllm': str(vllm.__version__), 'vllm_file': vllm.__file__,
          'device': torch.mlu.get_device_name(0), 'correctness': correctness,
          'warmups': warmups, 'measured': measured,
          'median_s': statistics.median(x['elapsed_s'] for x in measured)})


def _launch_kind():
    # Classify Python startup without storing arbitrary command-line arguments.
    if '--child' in sys.argv:
        return 'launcher'
    args = ' '.join(getattr(sys, 'orig_argv', []))
    for name in ('resource_tracker', 'spawn_main', 'forkserver'):
        if 'multiprocessing' in args and name in args:
            return name
    return 'other'


def _seal(folder, timeout=90):
    """Linux: wait outside timed generation for all sitecustomize writers."""
    import fcntl
    deadline = time.monotonic() + timeout
    with (folder / 'writers.lock').open('a') as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'processes still writing to {folder}')
                time.sleep(0.2)
        (folder / 'sealed').touch(exist_ok=False)


def _snapshot(run_dir, mode, run_id, digest):
    """Read counters and events as one snapshot, including zero-hit helpers."""
    folder = run_dir / mode
    if not (folder / 'sealed').is_file() or list(folder.glob('startup_error.*')):
        raise RuntimeError(f'{mode}: unsealed run or startup errors')
    data = json.loads((folder / 'result.json').read_bytes())
    counts, events, processes = {}, [], {}
    counters = sorted(folder.glob('aten_hits.*'))
    files = sorted(folder.glob('events.*.jsonl'))
    for path in counters:
        pid = path.name.split('.', 1)[1]
        n = json.loads(path.read_bytes())[MATH_OP]
        if not pid.isdecimal() or str(int(pid)) != pid or type(n) is not int or n < 0:
            raise ValueError(f'invalid counter: {path}')
        counts[pid] = n
    if not counts or {p.name for p in files} != {f'events.{pid}.jsonl' for pid in counts}:
        raise ValueError(f'{mode}: PID mismatch: shards={list(counts)}, events={[p.name for p in files]}')
    for path in files:
        pid = path.name.split('.')[1]
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if any(str(e['pid']) != pid or e['run_id'] != run_id or e.get('mode', mode) != mode
               for e in rows):
            raise ValueError(f'wrong PID, mode or run: {path}')
        regs = [e for e in rows if e['kind'] == 'registration_audit']
        if (len(regs) != 1 or regs[0]['script_sha256'] != digest
                or Path(regs[0]['counter_file']).name != f'aten_hits.{pid}'
                or sum(e['kind'] == 'installed' for e in rows) != 1):
            raise ValueError(f'incomplete or inconsistent registration: {path}')
        calls = [e for e in rows if e['kind'] == 'prefill_math']
        processes[pid] = dict(ppid=regs[0]['ppid'], launch_kind=regs[0]['launch_kind'],
                              launcher=pid == str(data['pid']), prefill_calls=len(calls),
                              a1_hits=counts[pid], event_count=len(rows))
        events.extend(rows)
    if str(data['pid']) not in counts:
        raise ValueError(f'{mode}: missing launcher counter')
    if data['median_s'] != statistics.median(x['elapsed_s'] for x in data['measured']):
        raise ValueError(f'{mode}: inconsistent median')
    return dict(data, events=events, aten_hits_by_pid=counts, processes=processes,
                count_shards=[f'{mode}/{p.name}' for p in counters],
                event_files=[f'{mode}/{p.name}' for p in files])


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
    _seal(folder)


# The bridge is scoped to this test run. Its module name is reused by __main__
# below, preserving Library references in the parent as well as spawn workers.
_BRIDGE = '''import importlib.util, os, sys, traceback
from pathlib import Path
if os.environ.get("MLU590_C2_MODE") in ("baseline", "inject"):
    try:
        import fcntl
        folder = Path(os.environ["MLU590_C2_DIR"])
        # Keep the descriptor open until interpreter exit, including spawn helpers.
        _writer_fd = os.open(folder / "writers.lock", os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(_writer_fd, fcntl.LOCK_SH)
        if (folder / "sealed").exists():
            raise RuntimeError("late Python startup after audit was sealed")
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
    groups = [[d['correctness'], *d['warmups'], *d['measured']] for d in (base, inj)]
    results = [r for group in groups for r in group]
    enough = all([r['phase'] for r in group] == expected for group in groups)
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


def _compact(evidence):
    # Never rescan a live directory to produce a second, divergent PID list.
    args = argparse.Namespace(**evidence['config'])
    obj = {k: evidence[k] for k in ('op','profile','consumer_type','tier','dispatch_key','platform','scope','impl','run_id','script_version','script_sha256','status')}
    obj.update(model=args.model, model_impl='auto (vLLM default)',
        explicit_path='TMOFlashAttentionImpl.forward -> dense prefill mlu_ops.flash_attention adapter -> aten::_scaled_dot_product_attention_math -> A1 mlu590 in inject only',
        baseline_path='same dense MATH adapter without A1',
        prompt_ids=args.prompt_ids[0] if len(args.prompt_ids)==1 else args.prompt_ids,
        max_tokens=args.max_tokens, seed=args.seed, dtype=args.dtype, warmup=args.warmup,
        repeats=args.repeats, date=evidence['date'], commit_hint=evidence['source']['commit'],
        source=evidence['source'], script_copy=SCRIPT_COPY,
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
            'count_shards': d['count_shards'], 'event_files': d['event_files'],
            'processes': d['processes']}
    for k in ('assertions','injection_hits','business_phase_a1_hits','performance','error'):
        if k in evidence:
            obj[k] = evidence[k]
    return obj


def _verify(run_dir):
    """Rebuild both summaries from disk, without importing the archived code."""
    evidence = json.loads((run_dir / 'evidence.json').read_bytes())
    digest = hashlib.sha256((run_dir / SCRIPT_COPY).read_bytes()).hexdigest()
    if (digest != evidence['script_sha256'] or digest != evidence['source']['script_sha256']
            or digest != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            or (run_dir / 'injection/sitecustomize.py').read_bytes() != _BRIDGE.encode()):
        raise ValueError('collector or sitecustomize bytes differ; use the exact collection version')
    cfg = evidence['config']
    runs = {}
    for mode in MODES:
        config = json.loads((run_dir / mode / 'config.json').read_bytes())
        if config != dict(cfg, mode=mode):
            raise ValueError(f'{mode}: different configuration')
        runs[mode] = _snapshot(run_dir, mode, evidence['run_id'], digest)
        if runs[mode] != evidence['runs'][mode]:
            raise ValueError(f'{mode}: raw data differs from evidence.json')
    checks, details = _validate(runs, cfg['prompt_ids'], cfg['warmup'], cfg['repeats'], evidence['run_id'])
    if (not all(checks.values()) or checks != evidence['assertions'] or evidence['status'] != 'PASS'
            or any(evidence[k] != v for k, v in details.items())
            or _compact(evidence) != json.loads((run_dir / SUMMARY).read_bytes())):
        raise ValueError('failed replay or inconsistent evidence summaries')
    for mode, data in runs.items():
        print(f"{mode}: {data['aten_hits_by_pid']}  total={sum(data['aten_hits_by_pid'].values())}")
    print(f"verified {evidence['run_id']} commit={evidence['source']['commit']} sha256={digest}")


def _archive(run_dir, evidence):
    # Explicit allowlist: exclude logs, Python caches, weights and unrelated files.
    names = ['evidence.json', SUMMARY, SCRIPT_COPY, 'injection/sitecustomize.py']
    for mode, data in evidence['runs'].items():
        names.extend(f'{mode}/{n}' for n in ('config.json', 'result.json', 'sealed'))
        names.extend(data['count_shards'])
        names.extend(data['event_files'])
    archive = run_dir.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as zf:
        for name in names:
            zf.write(run_dir / name, f'{run_dir.name}/{name}')
    print(f'archive={archive} sha256={hashlib.sha256(archive.read_bytes()).hexdigest()}')


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--verify':
        _verify(Path(sys.argv[2]))
        return 0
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
    source = _source(root)
    print(f"C2 script={VERSION} commit={source['commit']} sha256={source['script_sha256']}", flush=True)
    run_dir = args.out.resolve() / ('run_' + uuid.uuid4().hex)
    (run_dir / 'injection').mkdir(parents=True)
    (run_dir / 'injection/sitecustomize.py').write_bytes(_BRIDGE.encode())
    (run_dir / SCRIPT_COPY).write_bytes(Path(__file__).read_bytes())
    evidence = {'op': 'sdpa_math', 'platform': 'mlu590', 'tier': 'C2',
                'scope': 'ordinary causal prefill only; decode and cache management native',
                'consumer_type': 'vllm-enginecore', 'dispatch_key': 'AutogradPrivateUse1',
                'evidence_version': 6, 'script_version': VERSION, 'source': source,
                'date': date.today().isoformat(), 'script_sha256': source['script_sha256'],
                'config': dict(vars(args), model=str(Path(args.model).resolve()), out=str(args.out)),
                'profile': args.profile,
                'environment': {k: os.environ.get(k) for k in ('MLU_VISIBLE_DEVICES', 'PYTORCH_CNDEV_BASED_MLU_CHECK')},
                'impl': 'mlu590', 'run_id': run_dir.name, 'runs': {},
                'timing': 'blocking LLM.generate wall time; includes instrumentation',
                'status': 'FAIL'}
    try:
        for mode in MODES:
            _run(mode, args, root, run_dir)
        if _source(root) != source:
            raise RuntimeError('source changed during collection')
        for mode in MODES:
            evidence['runs'][mode] = _snapshot(run_dir, mode, run_dir.name, source['script_sha256'])
        checks, details = _validate(evidence['runs'], ids, args.warmup,
                                    args.repeats, run_dir.name)
        evidence.update(assertions=checks, **details,
                        status='PASS' if all(checks.values()) else 'FAIL')
        if evidence['status'] == 'PASS':
            _json(run_dir / 'evidence.json', evidence)
            _json(run_dir / SUMMARY, _compact(evidence))
            _verify(run_dir)
            _archive(run_dir, evidence)
    except Exception as exc:
        evidence['status'] = 'FAIL'
        evidence['error'] = repr(exc)
        print(f'ERROR: {exc}', file=sys.stderr)
    finally:
        _json(run_dir / 'evidence.json', evidence)
        _json(run_dir / SUMMARY, _compact(evidence))
        print(f"status={evidence['status']} out={run_dir / 'evidence.json'}")
    return 0 if evidence['status']=='PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
