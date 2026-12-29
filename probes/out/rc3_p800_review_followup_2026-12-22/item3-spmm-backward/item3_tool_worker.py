#!/usr/bin/env python3
"""Issue #88 item 3, tool-level check: the acceptance verifier's own spmm light consumer
(3x3 CSR, 4 nnz, 3x4 rhs; out / loss / dvalues / dRHS) driven through the verifier's
`--_worker` entry, with and without the CSR constructor autograd compatibility module.
Uses the UNMODIFIED RC3 wheel in the disposable venv (install / uninstall mirrored from
installed_checks.py).

Usage: item3_tool_worker.py --qual <dir with the wheel and verify_installed.py> --compat <module> --out <dir>
"""
import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

PROFILE = "p800-kunlunxin-gems5"
WHEEL = "flagos_op-0.17.0rc3-py3-none-any.whl"
MARKER = "FLAGOS_VERIFY_RESULT="
CLEAN = ("import importlib.util\nfrom importlib import metadata\n"
         "found = importlib.util.find_spec('flagos_op') is not None\n"
         "try:\n    metadata.distribution('flagos-op'); found = True\n"
         "except metadata.PackageNotFoundError:\n    pass\nraise SystemExit(1 if found else 0)\n")


def run(out, name, command, env, stdin=None):
    proc = subprocess.run(command, cwd=out, env=env, input=stdin, capture_output=True, text=True,
                          timeout=1800, start_new_session=True)
    (out / f"{name}.stdout").write_text(proc.stdout, encoding="utf-8")
    (out / f"{name}.stderr").write_text(proc.stderr, encoding="utf-8")
    marked = [l for l in proc.stdout.splitlines() if l.startswith(MARKER)]
    result = json.loads(marked[-1][len(MARKER):]) if marked else {"status": "failed", "error": "no marker"}
    print(f"[{name}] rc={proc.returncode} status={result.get('status')}", flush=True)
    return result


def flat(block):
    """[out, loss, dvalues, dRHS] flattened tensors -> list of value lists (or scalars)."""
    if isinstance(block, dict) and "values" in block:
        return block["values"]
    if isinstance(block, list):
        return [flat(item) for item in block]
    return block


def max_diff(a, b):
    pairs = zip(a, b) if isinstance(a, list) else [(a, b)]
    worst = 0.0
    for x, y in pairs:
        worst = max(worst, max_diff(x, y) if isinstance(x, list) else abs(x - y))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qual", required=True, type=Path)
    ap.add_argument("--compat", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    qual, out = a.qual.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    wheel = qual / WHEEL
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PYTHONOPTIMIZE", "PIP_TARGET",
                        "PIP_PREFIX", "PIP_USER", "PIP_CONFIG_FILE", "FLAGOS_OP_DISABLE")}
    env.update(PYTHONNOUSERSITE="1", PIP_NO_INDEX="1", PIP_NO_DEPS="1", PIP_USER="0")
    py = [sys.executable, "-I"]
    summary = {"steps": []}
    installed = False
    try:
        summary["steps"].append(("clean-environment", subprocess.run(py + ["-c", CLEAN], env=env, capture_output=True).returncode))
        pip = py + ["-m", "pip", "--isolated", "--disable-pip-version-check"]
        r = subprocess.run(pip + ["install", "--no-user", "--no-index", "--no-deps", "--prefix", sys.prefix, str(wheel)],
                           env=env, cwd=out, capture_output=True, text=True)
        (out / "install.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        summary["steps"].append(("install", r.returncode))
        installed = r.returncode == 0
        with zipfile.ZipFile(wheel) as zf:
            manifest = json.loads(zf.read("flagos_op/manifest.json"))
        profile = next(p for p in manifest["profiles"] if p["name"] == PROFILE)
        entry = next(e for e in manifest["entries"] if e["profile"] == PROFILE and e["operator"] == "spmm")
        base = {"profile": profile, "device": 0, "entries": [entry]}
        verifier = str(qual / "verify_installed.py")
        boot = ("import importlib.util, runpy, sys\n"
                f"spec = importlib.util.spec_from_file_location('compat', {str(a.compat.resolve())!r})\n"
                "module = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\nmodule.install()\n"
                f"sys.argv = ['verify_installed.py', '--_worker']\nrunpy.run_path({verifier!r}, run_name='__main__')\n")

        def worker(name, mode, compat, spawn=False):
            wenv = dict(env)
            wenv["FLAGOS_OP_DISABLE"] = "1" if mode == "baseline" else "0"
            payload = dict(base, mode=mode, **({"spawn": True} if spawn else {}))
            command = py + (["-c", boot] if compat else [verifier, "--_worker"])
            return run(out, name, command, wenv, stdin=json.dumps(payload))

        baseline = worker("baseline", "baseline", compat=False)
        m = (baseline.get("outputs") or {}).get("_sparse_mm") or (baseline.get("outputs") or {}).get("spmm")
        reference = flat(m["output"]) if m else None
        summary["baseline"] = {"status": baseline["status"], "hits": m.get("primary_hits") if m else None,
                               "reference_kind": m.get("reference_kind") if m else None}
        summary["runs"] = {}
        for name, mode, compat, spawn in (("only-without-compat", "only", False, False),
                                          ("only-with-compat", "only", True, False),
                                          ("context-with-compat", "context", True, False),
                                          ("spawn-with-compat", "only", True, True)):
            res = worker(name, mode, compat, spawn)
            rec = {"status": res["status"], "error": (res.get("error") or "").strip().splitlines()[-1:]}
            m = (res.get("outputs") or {}).get("_sparse_mm") or (res.get("outputs") or {}).get("spmm")
            if m:
                rec.update(hits=m.get("primary_hits"), reference_kind=m.get("reference_kind"))
                if reference is not None:
                    rec["max_abs_diff_vs_dense_reference"] = [max_diff(x, y) for x, y in zip(flat(m["output"]), reference)]
            rec["final_hits"] = ((res.get("diagnostics") or {}).get("operators", {}).get("_sparse_mm", {}) or {}).get("hits")
            summary["runs"][name] = rec
    finally:
        if installed:
            r = subprocess.run(py + ["-m", "pip", "--isolated", "--disable-pip-version-check", "uninstall", "-y", "flagos-op"],
                               env=env, cwd=out, capture_output=True, text=True)
            (out / "uninstall.log").write_text(r.stdout + r.stderr, encoding="utf-8")
            summary["steps"].append(("uninstall", r.returncode))
        summary["steps"].append(("restore", subprocess.run(py + ["-c", CLEAN], env=env, capture_output=True).returncode))
        summary["cleanup"] = "restored" if summary["steps"][-1][1] == 0 else "failed"
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
