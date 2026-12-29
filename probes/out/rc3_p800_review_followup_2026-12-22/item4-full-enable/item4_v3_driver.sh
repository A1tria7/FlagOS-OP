#!/usr/bin/env bash
# After-fix verification: default `import flag_gems` resolves to the fixed independent copy
# (via a temporary .pth in the disposable venv, so -I children see it too). Then rerun the
# full installed check with the patched verifier and the upstream probes.
set -u
W=<workdir>/r2/item4; OUT=$W/v3; rm -rf "$OUT"; mkdir -p "$OUT"; cd "$OUT"
PY=<workdir>/venv-gems5/bin/python
SITE=$($PY -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
WHEEL=<workdir>/r2/item1/qual-copy/flagos_op-0.17.0rc3-py3-none-any.whl
VERIFIER=<workdir>/r2/item1/qual-copy/verify_installed.py
SRC0=<kit>/results/p800-kunlunxin-gems5/p800-kunlunxin-gems5-upstream-pgx8x9i6/src
unset FLAGOS_OP_DISABLE PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONOPTIMIZE FORCE_NN_LINEAR
export CUDA_VISIBLE_DEVICES=2 PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_NO_DEPS=1 PIP_USER=0 PYTHONDONTWRITEBYTECODE=1
CLEAN='import importlib.util
from importlib import metadata
found = importlib.util.find_spec("flagos_op") is not None
try:
    metadata.distribution("flagos-op"); found = True
except metadata.PackageNotFoundError:
    pass
raise SystemExit(1 if found else 0)'
installed=0
cleanup() {
  rm -f "$SITE/zz_flaggems_copy.pth"
  if [ "$installed" = 1 ]; then $PY -I -m pip --isolated --disable-pip-version-check uninstall -y flagos-op > uninstall.log 2>&1; echo "uninstall rc=$?"; fi
  $PY -I -c "$CLEAN" > /dev/null 2>&1; echo "restore rc=$?"
  $PY -I -c "import flag_gems; print(flag_gems.__file__)" 2>/dev/null | tail -1 | sed -E 's#.*/site-packages/#site-packages/#' | sed 's/^/flag_gems after cleanup: /'
}
$PY -I -c "$CLEAN"; echo "clean-environment rc=$?"
$PY -I -m pip --isolated --disable-pip-version-check install --no-user --no-index --no-deps --prefix "$($PY -I -c 'import sys; print(sys.prefix)')" "$WHEEL" > install.log 2>&1; rc=$?; echo "install rc=$rc"; [ $rc -eq 0 ] && installed=1
printf "import sys; sys.path.insert(0, '%s')\n" "$W/v2-fix" > "$SITE/zz_flaggems_copy.pth"
$PY -I -c "import flag_gems, importlib; print('flag_gems:', flag_gems.__file__); print('copy.py:', importlib.import_module('flag_gems.runtime.backend._kunlunxin.ops.copy').__file__)" 2>/dev/null | tail -2 | sed -E 's#<workdir>/r2/item4/##'
timeout -s KILL 3600 $PY -I "$VERIFIER" --wheel "$WHEEL" --profile p800-kunlunxin-gems5 --device 0 --output "$OUT/p800-kunlunxin-gems5.json" > full.stdout 2> full.stderr; echo "full-verify rc=$?"
( cd "$SRC0" && FLAGOS_OP_DISABLE=1 timeout -s KILL 1200 $PY -I scripts/check_upstream_support.py --platform kunlunxin --device cuda:0 --output "$OUT/p800-kunlunxin-gems5-upstream.json" > upstream.stdout 2> upstream.stderr; echo "upstream rc=$?" )
cleanup
