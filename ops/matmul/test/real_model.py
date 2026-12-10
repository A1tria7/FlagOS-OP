#!/usr/bin/env python3
"""Isolated real vLLM C2: two native baselines, then an A1-injected engine."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

# tyf-2026-11-04-fix; tyf <tyanfeng@mail.ustc.edu.cn>
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent.parent


def ipc_directory(root: Path, run_dir: Path, phase: str) -> Path:
    """Keep vLLM's UUID socket below Linux sockaddr_un's 107-byte limit."""
    identity = hashlib.sha256(str(run_dir.resolve()).encode()).hexdigest()[:12]
    path = root.resolve() / identity / phase
    if len(os.fsencode(str(path))) + 1 + 36 > 107:
        raise ValueError('IPC root is too long; choose a shorter personal --ipc-root')
    path.mkdir(parents=True, exist_ok=True)
    return path


def compare_outputs(baseline: dict, candidate: dict, *, vocab_size: int,
                    atol: float = 0.05) -> dict:
    """Require exact token sequences and bounded FULL-vocabulary logprob error."""
    if (baseline['model_manifest'] != candidate['model_manifest'] or
            baseline['engine_config'] != candidate['engine_config'] or
            baseline['CUDA_VISIBLE_DEVICES'] != candidate['CUDA_VISIBLE_DEVICES'] or
            baseline.get('BIREN_VISIBLE_DEVICES') != candidate.get('BIREN_VISIBLE_DEVICES') or
            baseline['installed_source_sha256'] != candidate['installed_source_sha256']):
        raise ValueError('baseline/candidate model, engine or device identity differs')
    left, right = baseline['results'], candidate['results']
    if not left or len(left) != len(right):
        raise ValueError('missing requests or mismatched request counts')
    differences = []
    exact_tokens = 0
    for a, b in zip(left, right):
        if a['prompt_token_ids'] != b['prompt_token_ids']:
            raise ValueError('prompt mismatch')
        exact_tokens += a['output_token_ids'] == b['output_token_ids']
        if not a['output_token_ids'] or len(a['output_token_ids']) != len(b['output_token_ids']):
            raise ValueError('missing or mismatched generated tokens')
        if any(len(r['logprobs']) != len(r['output_token_ids']) for r in (a, b)):
            raise ValueError('missing per-token logprobs')
        for x, y in zip(a['logprobs'], b['logprobs']):
            expected_keys = {str(i) for i in range(vocab_size)}
            if set(x) != expected_keys or set(y) != expected_keys:
                raise ValueError('logprobs do not cover the full vocabulary')
            for key in x:
                if not math.isfinite(x[key]) or not math.isfinite(y[key]):
                    raise ValueError('nonfinite engine logprobs')
                differences.append(abs(x[key] - y[key]))
    max_error = max(differences)
    return {'passed': exact_tokens == len(left) and max_error <= atol,
            'requests': len(left), 'exact_token_sequences': exact_tokens,
            'logprobs_compared': len(differences), 'max_abs_logprob_error': max_error,
            'mean_abs_logprob_error': sum(differences) / len(differences),
            'abs_logprob_tolerance': atol}


def audit_hits(records: list[dict], injected: dict, engine_pids: set[int],
               expected_dispatch_key: str, expected_backend: str) -> dict:
    """Reject startup-only, driver-only, unmatched and non-model routing evidence."""
    shapes = Counter()
    pids = set()
    for entry in records:
        stack = entry["stack"]
        if not any("/vllm/model_executor/models/" in f["file"] for f in stack):
            continue
        pid = entry["pid"]
        if pid != injected["driver_pid"] and pid not in engine_pids:
            raise ValueError("A1 hits must be in the observed EngineCore process")
        if not (injected["started_at_unix"] <= entry["started_at"]
                <= entry["finished_at"] <= injected["finished_at_unix"]):
            raise ValueError("hit outside generation window")
        if any(f["function"] in ("_dummy_run", "profile_run") for f in stack):
            raise ValueError("profile calls do not count as model consumption")
        if (entry["dispatch_key"] != expected_dispatch_key or not entry["inference"]
                or entry["backend"] != expected_backend):
            raise ValueError(
                f"expected inference {expected_dispatch_key} -> {expected_backend} routing"
            )
        pids.add(pid)
        shapes[str([t["shape"] for t in entry["inputs"]])] += 1
    if not shapes:
        raise ValueError("no model-stage matmul trace calls in the generation window")
    return {"passed": True, "completed_model_calls": sum(shapes.values()),
            "engine_pids": sorted(pids),
            "routes": {f"{expected_dispatch_key}:inference": sum(shapes.values())},
            "input_shapes": dict(shapes)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True,
                    help='checkpoint made with prepare_c2_model.py')
    ap.add_argument('--out-dir', type=Path, required=True,
                    help='new, empty run directory on the personal data volume')
    ap.add_argument('--profile', default='p800-kunlunxin-gems5')
    ap.add_argument('--tensor-parallel-size', type=int, default=2)
    ap.add_argument('--dtype', choices=['bfloat16', 'float16', 'float32'], default='bfloat16')
    ap.add_argument('--timeout', type=int, default=300)
    ap.add_argument('--base-commit', default='unknown')
    ap.add_argument('--ipc-root', type=Path,
                    help='short personal directory for vLLM Unix sockets')
    args = ap.parse_args()
    if args.tensor_parallel_size < 1 or args.timeout < 1:
        ap.error('--tensor-parallel-size and --timeout must be positive')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        ap.error('--out-dir must be empty; evidence is never overwritten')
    model = args.model.resolve()
    from ops.matmul._profile import load_profile

    profile = load_profile(args.profile)
    manifest = json.loads((model / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        if hashlib.sha256((model / name).read_bytes()).hexdigest() != expected:
            ap.error('model hash mismatch: ' + name)
    vocab_size = json.loads((model / 'config.json').read_text())['vocab_size']
    run_dir = args.out_dir.resolve()
    ipc_root = args.ipc_root or run_dir / 'ipc'
    try:
        for phase in ('baseline', 'baseline_repeat', 'injected'):
            ipc_directory(ipc_root, run_dir, phase)
    except ValueError as exc:
        ap.error(str(exc))
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {'status': 'RUNNING', 'evidence_level': 'C2', 'profile': args.profile,
              'base_commit': args.base_commit, 'working_tree_modified': True,
              'started_at': datetime.now(timezone.utc).isoformat(),
              'model_manifest': manifest, 'tests': []}
    report['command'] = sys.argv
    report['software'] = {}
    for name in (
        "torch", "torch-br", "xmlir", "triton", "flag-gems", "xtorch-ops",
        "vllm", "vllm-plugin-fl", "transformers",
    ):
        try:
            report['software'][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            report['software'][name] = None
    report['software']['python'] = sys.version.split()[0]
    sources = [
        'register.py', 'kernel/_shape.py', 'kernel/torch_level.py',
        'kernel/triton_level.py', 'kernel/backends/__init__.py',
        'kernel/backends/p800_kunlunxin.py', 'kernel/backends/thead_ppu.py',
        'kernel/backends/mlu590.py', 'kernel/backends/biren.py',
        'test/real_model.py', 'test/real_model_runner.py',
        'test/prepare_c2_model.py',
    ]
    report['source_sha256'] = {str(Path('ops/matmul') / p):
                              hashlib.sha256((HERE / p).read_bytes()).hexdigest()
                              for p in sources}
    for p in ("injection/sitecustomize.py", "injection/a1_aten_ops.py"):
        report["source_sha256"][p] = hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    base_env = {k: v for k, v in os.environ.items() if not k.startswith('FLAGOS_MATMUL_')
                or k == 'FLAGOS_MATMUL_C2_DEBUG'}
    for key in ("FLAGOS_A1_ATEN_INJECT", "FLAGOS_C2_COUNT_DIR",
                "MATMUL_A1_TRACE_FILE", "MATMUL_A1_TRACE_MARKER"):
        base_env.pop(key, None)
    inherited_pythonpath = os.environ.get('PYTHONPATH', '')
    base_env.update({'PYTHONPATH': os.pathsep.join(
                         p for p in (str(ROOT), inherited_pythonpath) if p),
                     'PYTHONDONTWRITEBYTECODE': '1',
                     'VLLM_LOGGING_LEVEL': 'INFO', 'HF_HUB_OFFLINE': '1',
                     'TRANSFORMERS_OFFLINE': '1'})
    # Existing stack limitation, applied identically to ALL three engines.
    blacklist = set(filter(None, base_env.get('VLLM_FL_FLAGOS_BLACKLIST', '').split(',')))
    base_env['VLLM_FL_FLAGOS_BLACKLIST'] = ','.join(sorted(
        blacklist | {'bmm', 'copy_', 'lt', 'maximum'}))
    env_keys = ['CUDA_VISIBLE_DEVICES', 'XMLIR_MATMUL_FAST_MODE', 'OMP_NUM_THREADS',
                'MKL_NUM_THREADS', 'VLLM_FL_FLAGOS_BLACKLIST', 'VLLM_FL_PREFER',
                'VLLM_FL_PLATFORM', 'VLLM_PLUGINS', 'USE_FLAGGEMS', 'VLLM_FL_PER_OP',
                'VLLM_FL_CONFIG', 'VLLM_FL_FLAGOS_WHITELIST', 'USE_RESHAPE_AND_CACHE_FLASH',
                'FLAGOS_MATMUL_C2_DEBUG', 'VLLM_FL_PLUGIN_MODULES', 'VLLM_FL_STRICT',
                'VLLM_FL_OP_CONFIG', 'VLLM_WORKER_MULTIPROC_METHOD',
                'VLLM_DISABLE_PYNCCL']
    report['environment'] = {k: base_env.get(k) for k in env_keys}

    def save_report():
        (run_dir / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')

    a1_impl = "triton" if profile.vendor == "kunlunxin" else "backend"

    def run(name: str, injected: bool = False):
        env = base_env.copy()
        env['VLLM_RPC_BASE_PATH'] = str(ipc_directory(ipc_root, run_dir, name))
        for key, subdir in [('TRITON_CACHE_DIR', 'triton'), ('XDG_CACHE_HOME', 'cache'),
                            ('TMPDIR', 'tmp'), ('HF_HOME', 'hf')]:
            path = run_dir / 'runtime' / name / subdir
            path.mkdir(parents=True, exist_ok=True)
            env[key] = str(path)
        command = [sys.executable, '-B', '-u', str(HERE / 'test/real_model_runner.py'),
                   '--model', str(model), '--out', str(run_dir / f'{name}.json'),
                   '--tensor-parallel-size', str(args.tensor_parallel_size),
                   '--dtype', args.dtype, '--profile', args.profile]
        if injected:
            marker = run_dir / 'generating'
            command += ['--marker', str(marker)]
            env.update({'PYTHONPATH': os.pathsep.join(
                            p for p in (
                                str(ROOT / 'injection'), str(ROOT),
                                inherited_pythonpath,
                            ) if p),
                        'FLAGOS_A1_ATEN_INJECT': '1', 'FLAGOS_A1_OPS': 'matmul',
                        'FLAGOS_TEMPLATES_ROOT': str(ROOT),
                'A1_PLATFORM': args.profile,
                'A1_DISPATCH_KEY': profile.dispatch_key,
                'FLAGOS_A1_IMPL': a1_impl,
                        'FLAGOS_C2_COUNT_DIR': str(run_dir / 'count'),
                        'FLAGOS_C2_DUMP_MODE': 'atexit',
                        'MATMUL_A1_TRACE_FILE': str(run_dir / 'hits.{pid}.jsonl'),
                        'MATMUL_A1_TRACE_MARKER': str(marker)})
        record = {'name': name, 'command': command,
                  'env_overrides': {k: v for k, v in env.items() if base_env.get(k) != v}}
        report['tests'].append(record)
        save_report()
        start = time.monotonic()
        print(f'C2 starting {name}; log={run_dir / (name + ".log")}', flush=True)
        with (run_dir / (name + '.log')).open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                record['timeout'] = True
                code = process.returncode
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        record.update(exit_code=code, seconds=round(time.monotonic() - start, 3))
        save_report()
        if code or record.get('timeout'):
            raise RuntimeError(f'{name} failed, exit={code}; see {name}.log')
        return json.loads((run_dir / (name + '.json')).read_text())

    save_report()
    try:
        baseline = run('baseline')
        repeated = run('baseline_repeat')
        report['baseline_stability'] = compare_outputs(baseline, repeated, vocab_size=vocab_size)
        if not report['baseline_stability']['passed']:
            raise ValueError('baseline stability check failed')
        injected = run('injected', True)
        report['output_comparison'] = compare_outputs(baseline, injected, vocab_size=vocab_size)
        records = [json.loads(line) for f in sorted(run_dir.glob('hits.*.jsonl'))
                   for line in f.read_text().splitlines()]
        engine_pids = {int(p) for p in re.findall(r'(?:EngineCore|Worker)[^\n]*?pid=(\d+)',
                                                 (run_dir / 'injected.log').read_text())}
        report['routing'] = audit_hits(
            records, injected, engine_pids,
            profile.dispatch_key, a1_impl,
        )
        report['generation_seconds'] = {
            label: run['finished_at_unix'] - run['started_at_unix']
            for label, run in (('baseline', baseline), ('baseline_repeat', repeated),
                               ('injected', injected))
        }
        report['status'] = 'PASS' if report['output_comparison']['passed'] else 'FAIL'
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        report.update(status='FAIL', error=str(exc))
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    save_report()
    print(json.dumps({k: v for k, v in report.items() if k in
                      ('status', 'error', 'baseline_stability', 'output_comparison', 'routing')}), flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
