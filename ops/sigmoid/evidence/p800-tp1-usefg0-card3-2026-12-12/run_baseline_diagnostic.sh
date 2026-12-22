#!/usr/bin/env bash
set -uo pipefail

repo=/workdir/FlagOS-OP-sigmoid-tp1-final
evidence="$repo/ops/sigmoid/evidence/p800-tp1-usefg0-card3-2026-12-12"
python=/root/miniconda/envs/python310_torch29_cuda/bin/python3

if [[ -e "$evidence/baseline.json" || -e "$evidence/exit_code.txt" ]]; then
  echo "refusing to overwrite an existing diagnostic result" >&2
  exit 125
fi

date '+%F %T %Z' > "$evidence/started_at.txt"
env \
  -u FLAGOS_A1_ATEN_INJECT \
  -u FLAGOS_TEMPLATES_ROOT \
  USE_FLAGGEMS=0 \
  CUDA_VISIBLE_DEVICES=3 \
  XPU_VISIBLE_DEVICES=3 \
  A1_VLLM_TP=1 \
  A1_VLLM_SEED=20260823 \
  FLAGOS_C2_LOGICAL_DEVICE=cuda:0 \
  FLAGOS_C2_RUN_ID=baseline-usefg0-card3-20261212 \
  timeout --signal=TERM --kill-after=30s 420s \
  "$python" "$repo/tests/framework_level/_aten_runner.py" \
  "$evidence/baseline.json" /models/random-qwen3-tiny \
  > "$evidence/baseline_runner.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$evidence/exit_code.txt"
date '+%F %T %Z' > "$evidence/finished_at.txt"
exit "$rc"
