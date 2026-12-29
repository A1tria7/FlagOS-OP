#!/usr/bin/env bash
# DIAGNOSTIC RE-TEST for issue #88 (not a formal kit run).
# Mirrors tools/platform_kit/installed_checks.py step by step in the same disposable venv,
# with ONE changed factor: verify_installed.py carries the single-hunk diagnostic patch
# (embedding native/dense reference forward keeps scale_grad_by_freq off). The wheel is the
# untouched RC3 wheel; check_qualification.py is the ORIGINAL one from the kit's qual dir.
set -u
D=<workdir>/diag-installed
PY=<workdir>/venv-gems5/bin/python
RUN=<kit>/results/p800-kunlunxin-gems5
ORIG_QUAL=$(ls -d "$RUN"/p800-kunlunxin-gems5-installed-*/qual | head -1)
PROFILE=p800-kunlunxin-gems5
WHEEL=$D/qual-diag/flagos_op-0.17.0rc3-py3-none-any.whl
W=$D/work
rm -rf "$W"; mkdir -p "$W"
unset FLAGOS_OP_DISABLE GELU_P800_IMPL PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES=2 PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_NO_DEPS=1 PIP_USER=0
PREFIX=$("$PY" -I -c 'import sys; print(sys.prefix)')
CLEAN='import importlib.util
from importlib import metadata
found = importlib.util.find_spec("flagos_op") is not None
try:
    metadata.distribution("flagos-op"); found = True
except metadata.PackageNotFoundError:
    pass
raise SystemExit(1 if found else 0)'
step() {
  local name=$1; shift
  echo "[$name] start $(date -Iseconds)"
  "$@" >"$W/$name.log" 2>&1
  local rc=$?
  echo "[$name] rc=$rc end $(date -Iseconds)"
  RETURN=$rc
}
cleanup() {
  step uninstall "$PY" -I -m pip --isolated --disable-pip-version-check uninstall -y flagos-op
  step restore "$PY" -I -c "$CLEAN"
}
echo "interp: $PY (prefix $PREFIX)"; echo "orig qual: $ORIG_QUAL"; sha256sum "$WHEEL"
step clean-environment "$PY" -I -c "$CLEAN"
step install "$PY" -I -m pip --isolated --disable-pip-version-check install --no-user --no-index --no-deps --prefix "$PREFIX" "$WHEEL"
if [ "$RETURN" -ne 0 ]; then cleanup; exit 1; fi
step verify "$PY" -I "$D/qual-diag/verify_installed.py" --wheel "$WHEEL" --profile "$PROFILE" --device 0 --output "$W/$PROFILE.json"
step qualification "$PY" -I -c 'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module("check_qualification",run_name="__main__",alter_sys=True)' "$ORIG_QUAL" --wheel "$WHEEL" "$W/$PROFILE.json"
cleanup
ls -la "$W"
