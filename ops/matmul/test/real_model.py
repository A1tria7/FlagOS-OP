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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def source_identity(requested_commit):
    """Report the checkout that supplied the runner, including unstaged changes."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    try:
        head = git("rev-parse", "HEAD")
        modified = bool(git("status", "--porcelain", "--untracked-files=normal"))
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"base_commit": None, "working_tree_modified": None}
    if requested_commit and not head.startswith(requested_commit):
        raise ValueError("--base-commit does not match the tested checkout")
    return {"base_commit": head, "working_tree_modified": modified}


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
               expected_dispatch_key: str, expected_backend: str, *,
               p800: bool = False, biren: bool = False,
               worker_device_maps: dict[int, dict[str, int]] | None = None) -> dict:
    """For per-worker visibility, supply verified PID -> logical -> physical maps."""
    shapes = Counter()
    pids = set()
    calls = []
    devices = {}
    for entry in records:
        if biren:
            from ops.matmul.test.biren_c2 import validate_hit
            validate_hit(entry, injected)
        stack = entry["stack"]
        if not any("/vllm/model_executor/models/" in f["file"] for f in stack):
            continue
        pid = entry["pid"]
        if p800:
            if pid == injected["driver_pid"] or pid not in engine_pids:
                raise ValueError("P800 requires a logged worker PID, not the driver")
            if not any(f["file"].endswith("/vllm/model_executor/models/gemma3n.py")
                       and f["function"] == "predict" for f in stack):
                raise ValueError("missing Gemma3nAltUp.predict frame")
            if any(re.search(r"(?:^|_)(?:profile|profiling|dummy_run|warm_?up)(?:_|$)",
                             f["function"], re.IGNORECASE) for f in stack):
                raise ValueError("startup calls do not count as generation")
            left, right = entry["inputs"]
            tokens = left["shape"][0]
            if (entry["op"] != "aten::matmul" or tokens <= 0
                    or left["shape"] != [tokens, 256, 4] or right["shape"] != [tokens, 4, 4]
                    or entry["output_shape"] != left["shape"]
                    or left["device"] != right["device"]
                    or any(t["dtype"] != "torch.bfloat16" or len(t["stride"]) != 3
                           or not re.fullmatch(r"cuda:(?:0|[1-9][0-9]*)", t["device"])
                           for t in (left, right))):
                raise ValueError("unexpected Gemma3n matmul inputs or output")
            device = left["device"]
            if devices.setdefault(pid, device) != device:
                raise ValueError("P800 worker changed logical device")
            calls.append({**entry, "stack": [f for f in stack if f["file"].endswith("/gemma3n.py")
                                             and f["function"] == "predict"]})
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
    if biren and len(records) != injected["after"]["count"] - injected["before"]["count"]:
        raise ValueError("A1 counter delta disagrees with generation trace")
    if not shapes:
        raise ValueError("no model-stage matmul trace calls in the generation window")
    result = {"passed": True, "completed_model_calls": sum(shapes.values()),
              "engine_pids": sorted(pids),
              "routes": {f"{expected_dispatch_key}:inference": sum(shapes.values())},
              "input_shapes": dict(shapes)}
    if p800:
        if len(pids) != injected["engine_config"]["tensor_parallel_size"]:
            raise ValueError("incomplete TP worker coverage")
        # A process-local cuda:0 is only distinguishable with a verified map.
        seen = set()
        result["worker_devices"] = []
        for pid, logical in sorted(devices.items()):
            physical = None
            if worker_device_maps is not None:
                physical = worker_device_maps.get(pid, {}).get(logical)
                if type(physical) is not int or physical < 0:
                    raise ValueError("missing or invalid physical device mapping")
            identity = logical if physical is None else physical
            if identity in seen:
                raise ValueError("TP workers share a device")
            seen.add(identity)
            result["worker_devices"].append(
                {"pid": pid, "logical_device": logical, "physical_device": physical})
        result["worker_model_calls"] = calls
    return result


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
    ap.add_argument('--base-commit', help='optional expected Git HEAD (full SHA or prefix)')
    ap.add_argument('--ipc-root', type=Path,
                    help='short personal directory for vLLM Unix sockets')
    args = ap.parse_args()
    if args.tensor_parallel_size < 1 or args.timeout < 1:
        ap.error('--tensor-parallel-size and --timeout must be positive')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        ap.error('--out-dir must be empty; evidence is never overwritten')
    model = args.model.resolve()
    from ops.matmul._profile import load_profile

    profile = load_profile("mlu590" if args.profile == "cambricon-matmul-c2" else args.profile)
    p800 = profile.vendor == "kunlunxin"
    biren = profile.vendor == "biren"
    inference_key = profile.dispatch_key
    if p800 or biren:
        from ops.matmul.register import backends, inference_key_for_backend
        inference_key = inference_key_for_backend(backends.backend_name(profile.name))
    if biren and (args.tensor_parallel_size != 1 or args.dtype != "bfloat16"):
        ap.error("Biren C2 requires TP=1 and bfloat16")
    if p800:
        if args.tensor_parallel_size != 2 or args.dtype != "bfloat16":
            ap.error("P800 C2 requires TP=2 and bfloat16")
    manifest = json.loads((model / 'manifest.json').read_text())
    if p800 and (manifest["architecture"] != "Gemma3nForCausalLM"
                 or manifest["weights"] != "fixed random, NOT pretrained"
                 or "model.safetensors" not in manifest["files"]):
        ap.error("P800 C2 requires the fixed random Gemma3n checkpoint")
    try:
        identity = source_identity(args.base_commit if p800 or biren else None)
    except ValueError as exc:
        ap.error(str(exc))
    if p800 and not identity["base_commit"]:
        ap.error("P800 C2 requires a Git checkout to identify the tested sources")
    if not identity["base_commit"] and args.base_commit:
        identity["base_commit"] = args.base_commit
    for name, expected in manifest['files'].items():
        if hashlib.sha256((model / name).read_bytes()).hexdigest() != expected:
            ap.error('model hash mismatch: ' + name)
    if profile.vendor == "cambricon":
        from ops.matmul.test.mlu_c2 import collect
        return collect(args, manifest)
    vocab_size = json.loads((model / 'config.json').read_text())['vocab_size']
    if biren and (vocab_size != 256 or manifest.get("seed") != 20261104
                  or manifest.get("weights") != "fixed random, NOT pretrained"
                  or "model.safetensors" not in manifest["files"]):
        ap.error("Biren requires the fixed random 256-token checkpoint")
    run_dir = args.out_dir.resolve()
    ipc_root = args.ipc_root or run_dir / 'ipc'
    try:
        for phase in ('baseline', 'baseline_repeat', 'injected'):
            ipc_directory(ipc_root, run_dir, phase)
    except ValueError as exc:
        ap.error(str(exc))
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {'status': 'RUNNING', 'evidence_level': 'C2', 'profile': args.profile,
              **identity, 'registration_dispatch_key': profile.dispatch_key,
              'inference_dispatch_key': inference_key,
              'started_at': datetime.now(timezone.utc).isoformat(),
              'model_manifest': manifest, 'tests': []}
    report['command'] = sys.argv
    report['software'] = {}
    for name in (
        "torch", "torch-br", "xmlir", "triton", "flag-gems", "xtorch-ops",
        "vllm", "vllm-br", "vllm-plugin-fl", "transformers",
    ):
        try:
            report['software'][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            report['software'][name] = None
    report['software']['python'] = sys.version.split()[0]
    sources = [
        '__init__.py', '_profile.py', 'register.py', 'kernel/_shape.py', 'kernel/torch_level.py',
        'kernel/triton_level.py', 'kernel/backends/__init__.py',
        'kernel/backends/p800_kunlunxin.py', 'kernel/backends/thead_ppu.py',
        'kernel/backends/mlu590.py', 'kernel/backends/biren.py',
        'test/real_model.py', 'test/real_model_runner.py',
        'test/prepare_c2_model.py',
    ]
    if biren:
        sources.extend(["test/biren_c2.py", "test/mlu_c2.py", "test/mlu_worker.py"])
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
    if biren:
        for key in ("FLAGOS_A1_IMPL", "FLAGOS_A1_OPS", "A1_PLATFORM", "A1_DISPATCH_KEY"):
            base_env.pop(key, None)
        base_env.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_HOST_IP="127.0.0.1",
                        BRTB_ENABLE_SUPA_FALLBACK="0", PYTHONHASHSEED="0")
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
    if biren:
        env_keys.extend(["BIREN_VISIBLE_DEVICES", "BRTB_ENABLE_SUPA_FALLBACK", "PYTHONHASHSEED",
                         "VLLM_ENABLE_V1_MULTIPROCESSING"])
    report['environment'] = {k: base_env.get(k) for k in env_keys}

    def save_report():
        (run_dir / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')

    a1_impl = "triton" if p800 else "native" if biren else "backend"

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
        data = json.loads((run_dir / (name + '.json')).read_text())
        if biren:
            from ops.matmul.test.biren_c2 import validate_engine
            from ops.matmul.test.real_model_runner import PROMPTS
            if data["driver_pid"] != process.pid or data["model_manifest"] != manifest:
                raise ValueError("Biren PID or checkpoint mismatch")
            validate_engine(data, injected, PROMPTS)
            record["pid"] = process.pid
            record.update({k: data[k] for k in ("engine", "before", "after")})
            save_report()
        return data

    save_report()
    try:
        baseline = run('baseline')
        repeated = run('baseline_repeat')
        report['baseline_stability'] = compare_outputs(baseline, repeated, vocab_size=vocab_size)
        if not report['baseline_stability']['passed']:
            raise ValueError('baseline stability check failed')
        if biren:
            from ops.matmul.test.mlu_c2 import compare
            if not all(compare(baseline, run_data)["passed"] for run_data in (baseline, repeated)):
                raise ValueError("native outputs unstable across generation windows")
        injected = run('injected', True)
        report['output_comparison'] = compare_outputs(baseline, injected, vocab_size=vocab_size)
        if biren:
            from ops.matmul.test.biren_c2 import evaluate
            report.update(evaluate(run_dir, report["tests"]))
        else:
            records = [json.loads(line) for f in sorted(run_dir.glob('hits.*.jsonl'))
                       for line in f.read_text().splitlines()]
            log = (run_dir / 'injected.log').read_text()
            pattern = r'Worker[^\n]*?pid=(\d+)' if p800 else r'(?:EngineCore|Worker)[^\n]*?pid=(\d+)'
            engine_pids = {int(p) for p in re.findall(pattern, log)}
            report["routing"] = audit_hits(
                records, injected, engine_pids,
                inference_key, a1_impl, p800=p800,
            )
        if p800:
            report['worker_model_calls'] = report['routing'].pop('worker_model_calls')
        if p800 or biren:
            report['injected_generation'] = {
                key: injected[key] for key in ('driver_pid', 'engine_config', 'started_at_unix',
                                               'finished_at_unix', 'engine_mode')}
            report['consumer_type'] = 'vllm-enginecore'
            report['installed_source_sha256'] = injected['installed_source_sha256']
            report['output_token_ids'] = {
                phase: [r['output_token_ids'] for r in data['results']]
                for phase, data in (('baseline', baseline), ('baseline_repeat', repeated),
                                    ('injected', injected))}
            report['source_artifacts'] = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(run_dir.iterdir())
                if path.suffix in ('.json', '.jsonl', '.log') and path.name != 'summary.json'}
            if biren:
                for path in sorted((run_dir / "count").glob("*.json")):
                    report["source_artifacts"]["count/" + path.name] = hashlib.sha256(
                        path.read_bytes()).hexdigest()
        report['generation_seconds'] = {
            label: run['finished_at_unix'] - run['started_at_unix']
            for label, run in (('baseline', baseline), ('baseline_repeat', repeated),
                               ('injected', injected))
        }
        report['status'] = 'PASS' if report['output_comparison']['passed'] else 'FAIL'
        if biren and report["exit_code"]:
            report["status"] = "PENDING" if report["correctness"]["correctness_verdict"] == "PASS" else "FAIL"
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        report.update(status='FAIL', error=str(exc))
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    save_report()
    print(json.dumps({k: v for k, v in report.items() if k in
                      ('status', 'error', 'baseline_stability', 'output_comparison', 'routing')}), flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
