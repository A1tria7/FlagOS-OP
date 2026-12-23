"""CPU-only rejection tests against an actual MLU C2 collection, without editing it."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ops.matmul.test.mlu_c2 import evaluate, read


def run(root):
    original = evaluate(root)
    if not original["correctness"]["evidence_complete"]:
        raise AssertionError("expected a full collection")
    cases = ("empty", "duplicate", "missing_prompt", "vocab", "pid", "driver",
             "warmup_only", "no_correctness", "no_measured", "missing_record",
             "key", "fallback", "counter", "token", "logprob", "prompt_logprob")
    for case in cases:
        with tempfile.TemporaryDirectory() as tmp:
            clone = Path(tmp) / "replay"
            shutil.copytree(root, clone)
            path = clone / "injected"
            outputs = path / "llm.json"
            d = read(outputs)
            rows = d["windows"][1]["results"]
            shard, = path.glob("worker.*.jsonl")
            events = [json.loads(line) for line in shard.read_text().splitlines()]
            hit = next(e for e in events if e["kind"] == "matmul" and
                       d["windows"][1]["start"] <= e["start"] < d["windows"][1]["end"])
            if case == "empty":
                rows[0]["output_token_ids"] = []
            elif case == "duplicate":
                rows[1] = rows[0]
            elif case == "missing_prompt":
                rows.pop()
            elif case == "vocab":
                del rows[0]["logprobs"][0]["0"]
            elif case == "pid":
                hit["pid"] = d["driver_pid"]
            elif case == "driver":
                d["driver_pid"] = hit["pid"]
            elif case in ("warmup_only", "no_correctness", "no_measured"):
                phases = {"warmup_only": ["correctness", "measured"],
                          "no_correctness": ["correctness"], "no_measured": ["measured"]}[case]
                # Leave totals and sequence numbers intact. Only attribution changes.
                for event in events:
                    if event["kind"] == "matmul" and any(
                            w["phase"] in phases and w["start"] <= event["start"] < w["end"]
                            for w in d["windows"]):
                        event["start"] = event["time"] = d["windows"][0]["start"]
            elif case == "missing_record":
                events.remove(hit)
            elif case == "key":
                hit["key"] = "AutogradPrivateUse1"
            elif case == "fallback":
                hit["launches"] = 0
            elif case == "counter":
                with next(path.glob("aten.*")).open("ab") as f:
                    f.write(b"1")
            elif case == "token":
                rows[0]["output_token_ids"][0] ^= 1
            elif case == "logprob":
                rows[0]["logprobs"][0]["0"] += 1
            elif case == "prompt_logprob":
                rows[0]["prompt_logprobs"][0] += 1
            outputs.write_text(json.dumps(d))
            shard.write_text("".join(json.dumps(e) + "\n" for e in events))
            try:
                result = evaluate(clone)
            except ValueError as exc:
                print(case, "rejected", exc)
                continue
            failures = result["failed_checks"]
            if not result["exit_code"] or not any(
                    s.startswith(("correctness:", "logprob:")) for s in failures):
                raise AssertionError(f"{case} was not rejected for correctness: {failures}")
            print(case, "rejected", failures)
    print(f"{len(cases)} negative checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
