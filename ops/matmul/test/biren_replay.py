"""Recompute Biren C2 gates from the unmodified three-process evidence."""
# tyf-2026-12-23-fix
# tyf <tyanfeng@mail.ustc.edu.cn>
import argparse
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ops.matmul.test.biren_c2 import evaluate


def replay(root):
    report = json.loads((root / "summary.json").read_bytes())
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in [*root.iterdir(), *(root / "count").glob("*.json")]
             if p.suffix in {".json", ".jsonl", ".log"} and p.name != "summary.json"}
    if files != report["source_artifacts"]:
        raise ValueError("raw evidence hash mismatch")
    injected = json.loads((root / "injected.json").read_bytes())
    if (report["model_manifest"] != injected["model_manifest"]
            or report["installed_source_sha256"] != injected["installed_source_sha256"]
            or report["source_sha256"]["ops/matmul/test/real_model_runner.py"] != injected["runner_sha256"]
            or report["model_manifest"]["generator_sha256"] !=
            report["source_sha256"]["ops/matmul/test/prepare_c2_model.py"]):
        raise ValueError("model or installed source identity differs")
    result = evaluate(root, report["tests"])
    # statistics.pstdev in CPython 3.10 and 3.12 may differ by one final
    # rounding step. CV is descriptive. Gate inputs and verdicts remain exact.
    for name, stats in result["perf"]["runs"].items():
        stored = report["perf"]["runs"][name]["cv"]
        if not math.isfinite(stored) or abs(stats["cv"] - stored) > math.ulp(stored):
            raise ValueError("latency CV differs from raw samples")
        stats["cv"] = stored
    if any(report[k] != v for k, v in result.items()):
        raise ValueError("stored verdict differs from offline computation")
    print(result["acceptance_status"], result["failed_checks"], result["forward_hits"])
    return report


def reject_mutations(root, report):
    """Exercise the actual validator, independently of the file digest checks."""
    cases = ("empty", "duplicate", "token", "nonfinite", "wrong_pid", "helper_pid",
             "startup", "driver_only", "key", "backend", "fallback", "wrong_count",
             "missing", "warmup_only", "no_correctness", "no_measured")
    for case in cases:
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            for name in report["source_artifacts"]:
                target = dest / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / name, target)
            injected = dest / "injected.json"
            data = json.loads(injected.read_bytes())
            trace, = dest.glob("hits.*.jsonl")
            hits = [json.loads(line) for line in trace.read_text().splitlines()]
            row = data["windows"][-1]["results"][0]
            if case == "empty":
                row["output_token_ids"] = []
            elif case == "duplicate":
                data["windows"][-1]["results"][1] = row
            elif case == "token":
                row["output_token_ids"][0] ^= 1
            elif case == "nonfinite":
                row["logprobs"][0]["1"] = float("nan")
            elif case == "helper_pid":
                (dest / "count/matmul_hits_0.json").write_text('{"pid":0,"hits":0}')
            elif case == "missing":
                hits.pop()
            elif case == "wrong_count":
                data["after"]["count"] += 1
            elif case in {"warmup_only", "no_correctness", "no_measured"}:
                # Keep all calls and counters, remove the required stage label.
                for window in data["windows"]:
                    if case == "warmup_only" or case == "no_" + window["phase"]:
                        window["phase"] = "warmup"
            else:
                changes = {
                    "wrong_pid": dict(pid=0),
                    "startup": dict(stack=hits[-1]["stack"] + [{"function": "dummy_run"}]),
                    "driver_only": dict(stack=[{"file": "/tmp/driver.py", "function": "generate"}]),
                    "key": dict(dispatch_key="AutogradPrivateUse1"),
                    "backend": dict(backend="triton"),
                    "fallback": dict(fallback="aten"),
                }
                hits[-1].update(changes[case])
            injected.write_text(json.dumps(data))
            trace.write_text("".join(json.dumps(h) + "\n" for h in hits))
            try:
                result = evaluate(dest, report["tests"])
            except ValueError:
                continue
            if case != "token" or result["correctness"]["correctness_verdict"] != "FAIL":
                raise AssertionError(f"mutation not rejected as expected: {case}")
    print(len(cases), "negative checks passed")


def verify(path, negative):
    report = replay(path)
    if negative:
        reject_mutations(path, report)
    return report["exit_code"]


def verify_archive(path, negative):
    """Only unpack the fixed engine files, never arbitrary paths or code."""
    allowed = re.compile(r"summary\.json|(?:baseline(?:_repeat)?|injected)\.(?:log|json)"
                         r"|hits\.[0-9]+\.jsonl|count/matmul_hits_[0-9]+\.json")
    with tempfile.TemporaryDirectory() as d, zipfile.ZipFile(path) as archive:
        root = Path(d)
        (root / "count").mkdir()
        if len(archive.infolist()) != 9:
            raise ValueError("expected three engine runs and one counter/trace pair")
        for info in archive.infolist():
            if not allowed.fullmatch(info.filename) or info.file_size > 8 * 1024 * 1024:
                raise ValueError("unexpected archive member")
            with (root / info.filename).open("xb") as stream:
                stream.write(archive.read(info))
        return verify(root, negative)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="raw output directory or archived run ZIP")
    parser.add_argument("--negative", action="store_true")
    args = parser.parse_args()
    check = verify if args.root.is_dir() else verify_archive
    raise SystemExit(check(args.root, args.negative))
