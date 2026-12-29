#!/usr/bin/env bash
# spmm-only workers (mode only / context / spawn) through the real verifier, with the CSR
# constructor autograd compat installed in EVERY process via a temporary startup hook in the
# disposable venv. Payloads are built exactly as verify_installed.main() builds them.
set -u
OUT=<workdir>/r2/item3/hook-modes; rm -rf "$OUT"; mkdir -p "$OUT"; cd "$OUT"
PY=<workdir>/venv-gems5/bin/python
QUAL=<workdir>/r2/item1/qual-copy; WHEEL=$QUAL/flagos_op-0.17.0rc3-py3-none-any.whl
SITE=$($PY -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
unset FLAGOS_OP_DISABLE PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1
CLEAN='import importlib.util
from importlib import metadata
found = importlib.util.find_spec("flagos_op") is not None
try:
    metadata.distribution("flagos-op"); found = True
except metadata.PackageNotFoundError:
    pass
raise SystemExit(1 if found else 0)'
trap '[ -f "$SITE/zz_csr_compat.pth" ] && rm -f "$SITE/zz_csr_compat.pth" "$SITE/zz_csr_compat.py"; $PY -I -m pip --isolated --disable-pip-version-check uninstall -y flagos-op >/dev/null 2>&1; echo "restore rc=$($PY -I -c "$CLEAN" >/dev/null 2>&1; echo $?)"' EXIT
$PY -I -c "$CLEAN"; echo "clean-environment rc=$?"
$PY -I -m pip --isolated --disable-pip-version-check install --no-user --no-index --no-deps --prefix "$($PY -I -c 'import sys; print(sys.prefix)')" "$WHEEL" > install.log 2>&1; echo "install rc=$?"
cp <workdir>/r2/zz_csr_compat.py "$SITE/zz_csr_compat.py"; printf "import zz_csr_compat\n" > "$SITE/zz_csr_compat.pth"
BASE=$($PY -I - <<'PY'
import json, zipfile
z = zipfile.ZipFile("<workdir>/r2/item1/qual-copy/flagos_op-0.17.0rc3-py3-none-any.whl")
m = json.loads(z.read("flagos_op/manifest.json"))
p = next(x for x in m["profiles"] if x["name"] == "p800-kunlunxin-gems5")
e = next(x for x in m["entries"] if x["profile"] == p["name"] and x["operator"] == "spmm")
print(json.dumps({"profile": p, "device": 0, "entries": [e]}))
PY
)
for mode in baseline only context spawn; do
  # the tool's spawn scenario is mode "only" + spawn=True (see verify_installed.main())
  P=$($PY -I -c "import json,sys; d=json.load(sys.stdin); d['mode']='only' if '$mode'=='spawn' else '$mode'; d['spawn']=('$mode'=='spawn'); print(json.dumps(d))" <<< "$BASE")
  FLAGOS_OP_DISABLE=$([ $mode = baseline ] && echo 1 || echo 0) timeout -s KILL 900 $PY -I "$QUAL/verify_installed.py" --_worker > "$mode.stdout" 2> "$mode.stderr" <<< "$P"; rc=$?
  echo "[$mode] rc=$rc $($PY -I -c "
import json
t=open('$mode.stdout').read(); l=[x for x in t.splitlines() if x.startswith('FLAGOS_VERIFY_RESULT=')]
r=json.loads(l[-1][len('FLAGOS_VERIFY_RESULT='):]) if l else {}
m=(r.get('outputs') or {}).get('_sparse_mm') or {}
print(r.get('status'), 'hits=', m.get('primary_hits'), 'kind=', m.get('reference_kind'), (r.get('error') or '').strip().splitlines()[-1:])")"
done
