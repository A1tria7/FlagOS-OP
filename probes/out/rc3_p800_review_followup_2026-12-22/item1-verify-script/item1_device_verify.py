#!/usr/bin/env python3
"""Device verification for issue #88 item 1 (acceptance-script compatibility fix).

Runs the UNMODIFIED RC3 wheel with the patched scripts/verify_installed.py taken from an
independent copy of the RC3 source. Mirrors tools/platform_kit/installed_checks.py for the
install / uninstall part (disposable venv), then:

  1. full light-consumer run (1 baseline + 9 entries x 4 modes) with the patched verifier;
  2. embedding-only workers through the verifier's own `--_worker` entry for
     baseline / only / context / spawn, checking output, frequency-scaled gradient,
     zero padding-row gradient and hit counts after the context exits;
  3. the ORIGINAL check_qualification.py on the full report (expected to stay unvalidated).

Usage: item1_device_verify.py --qual <copy of the extracted qualification dir with the
patched verify_installed.py> --orig-qual <pristine extracted qualification dir> --out <dir>
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

PROFILE = "p800-kunlunxin-gems5"
WHEEL = "flagos_op-0.17.0rc3-py3-none-any.whl"
MARKER = "FLAGOS_VERIFY_RESULT="
CLEAN = (
    "import importlib.util\n"
    "from importlib import metadata\n"
    "found = importlib.util.find_spec('flagos_op') is not None\n"
    "try:\n"
    "    metadata.distribution('flagos-op'); found = True\n"
    "except metadata.PackageNotFoundError:\n"
    "    pass\n"
    "raise SystemExit(1 if found else 0)\n"
)


def run(out, name, command, *, cwd, env, stdin=None, timeout=3600):
    proc = subprocess.run(command, cwd=cwd, env=env, input=stdin, capture_output=True,
                          text=True, timeout=timeout, start_new_session=True)
    (out / f"{name}.stdout").write_text(proc.stdout, encoding="utf-8")
    (out / f"{name}.stderr").write_text(proc.stderr, encoding="utf-8")
    print(f"[{name}] rc={proc.returncode}", flush=True)
    return proc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qual", required=True, type=Path)
    ap.add_argument("--orig-qual", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    qual, orig, out = args.qual.resolve(), args.orig_qual.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    wheel = qual / WHEEL
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PYTHONOPTIMIZE", "PIP_TARGET",
                        "PIP_PREFIX", "PIP_USER", "PIP_CONFIG_FILE", "FLAGOS_OP_DISABLE")}
    env.update(PYTHONNOUSERSITE="1", PIP_NO_INDEX="1", PIP_NO_DEPS="1", PIP_USER="0")
    prefix = [sys.executable, "-I"]
    summary = {"profile": PROFILE, "python": sys.executable, "steps": []}
    step = lambda name, rc: summary["steps"].append({"name": name, "returncode": rc})  # noqa: E731
    installed = False
    try:
        step("clean-environment", run(out, "clean-environment", prefix + ["-c", CLEAN], cwd=out, env=env).returncode)
        pip = prefix + ["-m", "pip", "--isolated", "--disable-pip-version-check"]
        rc = run(out, "install", pip + ["install", "--no-user", "--no-index", "--no-deps", "--prefix", sys.prefix, str(wheel)],
                 cwd=out, env=env).returncode
        step("install", rc)
        installed = rc == 0
        with __import__("zipfile").ZipFile(wheel) as zf:
            manifest = json.loads(zf.read("flagos_op/manifest.json"))
        summary["verifier_sha256"] = hashlib.sha256((qual / "verify_installed.py").read_bytes()).hexdigest()
        summary["original_verifier_sha256"] = hashlib.sha256((orig / "verify_installed.py").read_bytes()).hexdigest()
        summary["wheel_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()

        # 1) full run with the patched verifier
        rc = run(out, "full", prefix + [str(qual / "verify_installed.py"), "--wheel", str(wheel),
                                         "--profile", PROFILE, "--device", "0", "--output", str(out / f"{PROFILE}.json")],
                 cwd=out, env=env).returncode
        step("full-verify", rc)
        full = json.loads((out / f"{PROFILE}.json").read_text())
        summary["full"] = {"status": full["status"], "cases": len(full["cases"]),
                           "by_mode": {}, "first_error": (full.get("errors") or [""])[-1].strip().splitlines()[-1:]}

        # 2) embedding-only workers through the verifier's own entry point
        profile = next(p for p in manifest["profiles"] if p["name"] == PROFILE)
        entry = next(e for e in manifest["entries"] if e["profile"] == PROFILE and e["operator"] == "embedding")
        base = {"profile": profile, "device": 0, "entries": [entry]}
        payloads = {"baseline": {**base, "mode": "baseline"},
                    "only": {**base, "mode": "only"},
                    "context": {**base, "mode": "context"},
                    "spawn": {**base, "mode": "only", "spawn": True}}
        workers = {}
        for name, payload in payloads.items():
            wenv = dict(env)
            wenv["FLAGOS_OP_DISABLE"] = "1" if name == "baseline" else "0"
            proc = run(out, f"worker-{name}", prefix + [str(qual / "verify_installed.py"), "--_worker"],
                       cwd=out, env=wenv, stdin=json.dumps(payload))
            marked = [l for l in proc.stdout.splitlines() if l.startswith(MARKER)]
            result = json.loads(marked[-1][len(MARKER):]) if marked else {"status": "failed", "error": "no marker"}
            workers[name] = result
        summary["workers"] = {}
        import math
        values = [math.sin(i * .37 + .19) * .1 for i in range(32 * 16)]
        import torch  # CPU only in this driver: independent oracle
        weight = torch.tensor(values, dtype=torch.float64).reshape(32, 16)
        ids = [[1, 1, 3], [2, 0, 4]]
        expected_out = torch.stack([weight[row] for row in sum(ids, [])]).reshape(2, 3, 16)
        counts = torch.zeros(32, dtype=torch.float64)
        for row in sum(ids, []):
            counts[row] += 1
        expected_grad = torch.zeros(32, 16, dtype=torch.float64)
        for row in range(32):
            if row != 0 and counts[row] > 0:
                expected_grad[row] = counts[row] / counts[row]  # sum of per-occurrence grads / frequency
        flat = lambda block: torch.tensor(block["values"], dtype=torch.float64).reshape(block["shape"])  # noqa: E731
        for name, result in workers.items():
            rec = {"status": result["status"], "error": (result.get("error") or "").strip().splitlines()[-1:]}
            measurement = (result.get("outputs") or {}).get("embedding")
            if measurement:
                out_t, grad_t = flat(measurement["output"][0]), flat(measurement["output"][1])
                rec.update(
                    hits=measurement.get("primary_hits"), inference_hits=measurement.get("inference_hits", 0),
                    reference_kind=measurement.get("reference_kind"),
                    out_max_abs_err=float((out_t - expected_out).abs().max()),
                    grad_max_abs_err=float((grad_t - expected_grad).abs().max()),
                    padding_row_max_abs=float(grad_t[0].abs().max()),
                    duplicated_row_1_value=float(grad_t[1, 0]),
                )
            ops = (result.get("diagnostics") or {}).get("operators", {}).get("embedding", {})
            rec["final_hits"] = ops.get("hits")
            rec["inference_output_present"] = bool(measurement and measurement.get("inference_output"))
            summary["workers"][name] = rec
        # 3) the original checker on the full report
        checker = ("import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); "
                   "runpy.run_module('check_qualification',run_name='__main__',alter_sys=True)")
        rc = run(out, "qualification-original", prefix + ["-c", checker, str(orig), "--wheel", str(wheel),
                                                          str(out / f"{PROFILE}.json")], cwd=out, env=env).returncode
        step("qualification-original", rc)
        summary["qualification_original"] = json.loads((out / "qualification-original.stdout").read_text())
    finally:
        if installed:
            step("uninstall", run(out, "uninstall", prefix + ["-m", "pip", "--isolated", "--disable-pip-version-check",
                                                              "uninstall", "-y", "flagos-op"], cwd=out, env=env).returncode)
        step("restore", run(out, "restore", prefix + ["-c", CLEAN], cwd=out, env=env).returncode)
        summary["cleanup"] = "restored" if summary["steps"][-1]["returncode"] == 0 else "failed"
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("cleanup", "full")}, ensure_ascii=False, indent=1))
    print(json.dumps(summary["workers"], ensure_ascii=False, indent=1))
    print(json.dumps(summary.get("qualification_original"), ensure_ascii=False))


if __name__ == "__main__":
    main()
