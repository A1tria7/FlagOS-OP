#!/usr/bin/env bash
# Copy matrix: native once; each variant x op under flag_gems.enable() in its own process.
set -u
W=<workdir>/r2/item4; OUT=$W/matrix; rm -rf "$OUT"; mkdir -p "$OUT"
PY=<workdir>/venv-gems5/bin/python
export CUDA_VISIBLE_DEVICES=2 CUDA_LAUNCH_BLOCKING=1 PYTHONDONTWRITEBYTECODE=1 FLAGOS_OP_DISABLE=1
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONOPTIMIZE
OPS="transpose_contiguous copy_contiguous_src copy_noncontiguous_src strided_slice_contiguous expand_contiguous"
one() { # name variant mode op
  timeout -s KILL 300 $PY -I <workdir>/r2/item4_copy_matrix.py "$2" "$3" "$4" > "$OUT/$1.out" 2> "$OUT/$1.err"; rc=$?
  n=$(grep -c FLAGGEMS_COPY_FALLBACK "$OUT/$1.err" || true)
  printf "%s rc=%s fallback_markers=%s " "$1" "$rc" "$n"
  $PY -I - "$OUT/$1.out" <<'PY'
import json, sys
text = open(sys.argv[1], encoding="utf-8").read()
line = [l for l in text.splitlines() if l.startswith("ITEM4_RESULT=")]
if not line:
    print("no result"); raise SystemExit
r = json.loads(line[-1][len("ITEM4_RESULT="):])
print({k: (("OK abs=%.1e" % v["max_abs_err"]) if v.get("ok") else v["error"][:90]) for k, v in r["results"].items()})
PY
}
one native site native all
for v in site v0-instrumented v1-no-copy v2-fix; do
  d=site; [ "$v" != site ] && d=$W/$v
  for op in $OPS; do one "enable__${v}__${op}" "$d" enable "$op"; done
done
