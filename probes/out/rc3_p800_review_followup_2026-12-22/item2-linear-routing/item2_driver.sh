#!/usr/bin/env bash
# Install the unmodified RC3 wheel into the disposable venv, run the linear-routing scenarios
# (one process each), uninstall, and confirm restoration.
set -u
W=<workdir>/r2/item2
PY=<workdir>/venv-gems5/bin/python
WHEEL=<workdir>/r2/item1/qual-copy/flagos_op-0.17.0rc3-py3-none-any.whl
rm -rf "$W"; mkdir -p "$W"; cd "$W"
unset FLAGOS_OP_DISABLE PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES=2 PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_NO_DEPS=1 PIP_USER=0 PYTHONDONTWRITEBYTECODE=1
CLEAN='import importlib.util
from importlib import metadata
found = importlib.util.find_spec("flagos_op") is not None
try:
    metadata.distribution("flagos-op"); found = True
except metadata.PackageNotFoundError:
    pass
raise SystemExit(1 if found else 0)'
echo "[$(date -Iseconds)] clean-environment rc=$($PY -I -c "$CLEAN"; echo $?)"
$PY -I -m pip --isolated --disable-pip-version-check install --no-user --no-index --no-deps --prefix "$($PY -I -c 'import sys; print(sys.prefix)')" "$WHEEL" > install.log 2>&1; echo "[$(date -Iseconds)] install rc=$?"
for sc in native only_default only_force all_default; do
  if [ "$sc" = only_force ]; then export FORCE_NN_LINEAR=1; else unset FORCE_NN_LINEAR; fi
  FLAGOS_OP_DISABLE=0 timeout -s KILL 600 $PY -I <workdir>/r2/item2_linear_routing.py "$sc" > "$sc.json" 2> "$sc.stderr"; rc=$?
  echo "[$(date -Iseconds)] scenario $sc rc=$rc bytes=$(wc -c < "$sc.json")"
done
unset FORCE_NN_LINEAR
$PY -I -m pip --isolated --disable-pip-version-check uninstall -y flagos-op > uninstall.log 2>&1; echo "[$(date -Iseconds)] uninstall rc=$?"
echo "[$(date -Iseconds)] restore rc=$($PY -I -c "$CLEAN"; echo $?)"
