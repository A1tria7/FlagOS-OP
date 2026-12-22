"""Remaining RC2 installed-check steps for the #91 diagnostic wheel, run separately.

The kit's ``installed_checks.py`` stops before ``qualification`` when the positive
verify returns non-zero (the diagnostic wheel's report is 48/49). This driver
re-installs the same diagnostic wheel into the same disposable venv with the kit's
own install command, then runs the steps that never executed, reusing the kit's
unchanged scripts and command strings:

  clean-environment, install, attached,
  qualification (on the first run's 48/49 report), reject-bad-hash,
  reject-wrong-profile, disabled, uninstall, restore

Usage: <disposable-venv-python> -I run_remaining_steps.py <output-dir>
"""
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import zipfile
from pathlib import Path

KIT_CHECKS = Path("/root/rc2/FlagOS-OP-0.17.0rc2-platform-tests/installed_checks.py")
QUAL = Path("/tmp/opencode/rc2fix-qual")
FIRST_RUN = Path("/tmp/opencode/rc2fix-results/installed-checks")
PROFILE = "ascend910"
WRONG = "thead-ppu-c2"

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=False)
work = OUT / "work"
work.mkdir()

spec = importlib.util.spec_from_file_location("installed_checks", KIT_CHECKS)
kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)

wheel = QUAL / kit.WHEEL
with zipfile.ZipFile(wheel) as archive:
    manifest = json.loads(archive.read("flagos_op/manifest.json"))
profile = next(p for p in manifest["profiles"] if p["name"] == PROFILE)
_lines = [line[len(kit.MARK):] for line in json.loads((FIRST_RUN / "preflight.json").read_text())["stdout"].splitlines() if line.startswith(kit.MARK)]
assert len(_lines) == 1, "first-run preflight marker missing"
preflight = json.loads(_lines[0])

env = {
    k: v for k, v in os.environ.items()
    if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PYTHONOPTIMIZE",
                 "PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PIP_CONFIG_FILE",
                 "FLAGOS_OP_DISABLE")
}
env.update(PYTHONNOUSERSITE="1", PIP_NO_INDEX="1", PIP_NO_DEPS="1", PIP_USER="0")

summary = {
    "kind": "rc2-installed-check-remaining-steps",
    "issue": 86,
    "pull": 91,
    "wheel": wheel.name,
    "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
    "profile": PROFILE,
    "other_profiles": sorted({p["name"] for p in manifest["profiles"]} - {PROFILE}),
    "python": sys.version.split()[0],
    "first_run_report_used": "first-run/ascend910.json (48/49)",
    "script_differences": [
        "Step sequence only: preflight, pip-check and verify are not repeated; their "
        "first-run logs are archived next to this summary.",
        "The wheel is installed again with the kit's own install command and prefix.",
        "qualification and reject-bad-hash use the first run's 48/49 report; the "
        "bad-hash copy only replaces wheel_sha256 with zeros.",
        "restore compares against the first run's preflight record (native result and "
        "dispatcher table hashes), captured before the first install.",
        "check_qualification.py, verify_installed.py and the RESTORE source are the "
        "kit's own, invoked unchanged.",
    ],
    "steps": [],
}


def run(name, tail, extra=None, timeout=900):
    command = [sys.executable, "-I", *tail]
    proc = subprocess.Popen(
        command, cwd=work, env={**env, **(extra or {})}, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
    data = {"name": name, "command": command, "returncode": proc.returncode,
            "timed_out": timed_out, "stdout": stdout, "stderr": stderr,
            "env_extra": extra or {}}
    with (OUT / f"{name}.json").open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    summary["steps"].append({"name": name, "returncode": proc.returncode,
                             "timed_out": timed_out, "log": f"{name}.json"})
    print(f"[{name}] exit {proc.returncode}, timed_out={timed_out}", flush=True)
    return data


installed = False
try:
    run("clean-environment", ["-c",
        "import importlib.util; from importlib import metadata;\n"
        "if importlib.util.find_spec('flagos_op') is not None: raise RuntimeError('flagos_op already installed')\n"
        "try: metadata.distribution('flagos-op')\n"
        "except metadata.PackageNotFoundError: pass\n"
        "else: raise RuntimeError('flagos-op distribution already installed')"])
    run("install", ["-m", "pip", "--isolated", "--disable-pip-version-check", "install",
                    "--no-user", "--no-index", "--no-deps", "--prefix", sys.prefix, str(wheel)])
    installed = True
    run("attached", ["-c",
        "import flag_gems,flagos_op,sysconfig; from pathlib import Path; s=flagos_op.status(); print(s);\n"
        "if not Path(flagos_op.__file__).resolve().is_relative_to(Path(sysconfig.get_path('purelib')).resolve()): raise RuntimeError('Installed outside selected interpreter')\n"
        "if not s['attached'] or s['operators']: raise RuntimeError('Integration not attached or registered early')"])
    run("qualification", kit.qualification_args(QUAL, wheel, FIRST_RUN / "ascend910.json"))
    parsed = json.loads((FIRST_RUN / "ascend910.json").read_text())
    parsed["wheel_sha256"] = "0" * 64
    bad = work / "ascend910.bad.json"
    bad.write_text(json.dumps(parsed))
    run("reject-bad-hash", kit.qualification_args(QUAL, wheel, bad))
    run("reject-wrong-profile", [str(QUAL / "verify_installed.py"), "--wheel", str(wheel),
                                 "--profile", WRONG, "--device", "0", "--output",
                                 str(work / "ascend910.wrong-profile.json")])
    run("disabled", ["-c",
        "import flag_gems,flagos_op;\n"
        "if flagos_op.status()['attached']: raise RuntimeError('Disable did not detach integration')"],
        extra={"FLAGOS_OP_DISABLE": "1"})
finally:
    try:
        if installed:
            run("uninstall", ["-m", "pip", "--isolated", "--disable-pip-version-check",
                              "uninstall", "-y", "flagos-op"])
        run("restore", ["-c", kit.RESTORE, json.dumps(profile), json.dumps(preflight)])
        summary["cleanup"] = "restored"
    except Exception as exc:  # noqa: BLE001
        summary["cleanup"] = "failed"
        summary["cleanup_error"] = repr(exc)
    (OUT / "remaining-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"wheel_sha256": summary["wheel_sha256"], "cleanup": summary["cleanup"],
                  "steps": [(s["name"], s["returncode"]) for s in summary["steps"]]}))
