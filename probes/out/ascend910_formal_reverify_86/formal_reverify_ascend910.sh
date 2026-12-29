#!/usr/bin/env bash
# issue #86：管理方指定的正式候选在 ascend910 上的复验入口。
#
# 只用 GitHub Release <tag> 的附件，按包内 README 的原命令逐项运行 run.py，不改包内任何文件。
# 用法：bash formal_reverify_ascend910.sh <tag> <workdir>
#
# 环境变量（脚本里没有写死的机器路径）：
#   SYSTEM_PY  厂商栈解释器，带 torch、torch_npu、FlagGems、Triton。默认 python3
#   BUILD_PY   manage / develop 用的解释器，另需 build、hatchling、PyYAML、pytest。默认同 SYSTEM_PY
#   REPO       默认 FLAG-OP/FlagOS-OP
#
# 通过标准见同目录 README.md。脚本不做通过与否的判定，只固定执行顺序并保留每一步的退出码与原始记录。
# 哈希核对失败时立即停止。
set -uo pipefail

TAG="${1:?usage: formal_reverify_ascend910.sh <tag> <workdir>}"
WORK="${2:?usage: formal_reverify_ascend910.sh <tag> <workdir>}"
REPO="${REPO:-FLAG-OP/FlagOS-OP}"
SYSTEM_PY="${SYSTEM_PY:-python3}"
BUILD_PY="${BUILD_PY:-$SYSTEM_PY}"
PROFILE=ascend910
C2_PROFILE=ascend910-c2-vllm
# STOP_AFTER=<download|environment|extract|kit-runs|installed>：跑到对应阶段后停止，
# 只用于不占用设备的流程演练（例如对旧候选验证下载与解包）。
STOP_AFTER="${STOP_AFTER:-}"
stop_after() {
  if [ -n "$STOP_AFTER" ] && [ "$STOP_AFTER" = "$1" ]; then
    say "STOP_AFTER=$1，按演练要求停止"
    exit 0
  fi
}

mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
REL="$WORK/release"
KIT="$WORK/kit"
RESULTS="$WORK/results"
OUT="$WORK/evidence"
LOG="$WORK/formal-reverify.log"
: > "$LOG"

say() { printf '\n=== %s | %s ===\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
record() { # record <label> <rc>
  echo "exit[$1]=$2" | tee -a "$LOG"
}
must() { # must <label> <command...>：退出码非 0 时停止
  local label="$1"; shift
  "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  record "$label" "$rc"
  if [ "$rc" -ne 0 ]; then
    say "STOP：$label 退出 $rc，保留原始记录后退出"
    exit "$rc"
  fi
}
must_retry() { # must_retry <label> <attempts> <sleep_s> <command...>：网络步骤重试，全部失败才停止
  local label="$1" attempts="$2" wait_s="$3"; shift 3
  local rc=1
  for _ in $(seq 1 "$attempts"); do
    "$@" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    [ "$rc" -eq 0 ] && break
    sleep "$wait_s"
  done
  record "$label" "$rc"
  if [ "$rc" -ne 0 ]; then
    say "STOP：$label 重试 $attempts 次后仍退出 $rc，保留原始记录后退出"
    exit "$rc"
  fi
}
keep() { # keep <label> <command...>：记录退出码，继续
  local label="$1"; shift
  "$@" 2>&1 | tee -a "$LOG"
  record "$label" "${PIPESTATUS[0]}"
}

unset FLAGOS_OP_DISABLE GELU_P800_IMPL ASCEND_RT_VISIBLE_DEVICES

say "download $TAG"
mkdir -p "$REL"
must_retry "release-download" 5 10 gh release download "$TAG" --repo "$REPO" -D "$REL"
must_retry "release-api" 5 10 gh api "repos/$REPO/releases/tags/$TAG" \
  --jq '{tag_name, target_commitish, published_at, prerelease, draft,
         assets: [.assets[] | {name, size, digest}]}' > "$WORK/release.json" 2>>"$LOG"
(cd "$REL" && sha256sum *) > "$WORK/release-sha256.txt"
must "release-sha256sum -c" bash -c 'cd "$1" && sha256sum -c SHA256SUMS' _ "$REL"
stop_after download

say "environment"
npu-smi info > "$WORK/npu-smi-info.txt" 2>&1 || true
cat > "$WORK/versions.py" <<'PY'
import json, os, sys
import torch, torch_npu, triton, flag_gems
print(json.dumps({
    "python": sys.version.split()[0], "executable": "<sys.prefix>/bin/python",
    "torch": torch.__version__, "torch_npu": torch_npu.__version__,
    "triton": triton.__version__, "flag_gems": flag_gems.__version__,
    "device_name": str(torch.npu.get_device_name(0)),
    "visible_device_count": torch.npu.device_count(),
    "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    "logical_device": "npu:0 = NPU 0 chip 0",
}, indent=2))
PY
"$SYSTEM_PY" -I "$WORK/versions.py" > "$WORK/versions.json" 2>>"$LOG"
record "versions" "$?"
cat "$WORK/versions.json" | tee -a "$LOG"
stop_after environment

say "extract kit"
mkdir -p "$KIT"
must "tar" tar -xzf "$REL"/FlagOS-OP-*-platform-tests.tar.gz -C "$KIT"
# 交接包内层目录（含 README.md / run.py / SHA256SUMS）
KIT="$(find "$KIT" -maxdepth 2 -type d -name 'FlagOS-OP-*-platform-tests' | head -1)"
test -n "$KIT" && test -f "$KIT/run.py" && test -f "$KIT/SHA256SUMS" || {
  say "STOP：解包后找不到交接包内层目录（run.py / SHA256SUMS）"
  exit 3
}
echo "kit inner dir resolved" | tee -a "$LOG"
(cd "$KIT" && sha256sum *) > "$WORK/kit-sha256.txt"
must "kit-sha256sum -c" bash -c 'cd "$1" && sha256sum -c SHA256SUMS' _ "$KIT"
stop_after extract

say "manage / develop / source / upstream"
for spec in "manage $PROFILE" "develop $PROFILE" "source $PROFILE" "source $C2_PROFILE" "upstream $PROFILE"; do
  set -- $spec
  keep "$1 $2" bash -c 'cd "$1" && shift && exec "$@"' _ "$KIT" "$BUILD_PY" -I run.py "$1" "$2" --results "$RESULTS"
done

stop_after kit-runs

say "installed，一次性 venv"
VENV="$WORK/venv-installed"
must "venv" "$SYSTEM_PY" -m venv --system-site-packages "$VENV"
cat > "$WORK/venv-preflight.py" <<'PY'
import importlib.util as u, pathlib, sys
assert u.find_spec("flagos_op") is None, "flagos_op already installed in the disposable venv"
assert pathlib.Path(sys.prefix, "pyvenv.cfg").is_file(), sys.prefix
print("disposable venv prefix:", sys.prefix)
PY
must "venv-preflight" "$VENV/bin/python" -I "$WORK/venv-preflight.py"
keep "installed $PROFILE" bash -c 'cd "$1" && shift && exec "$@"' _ "$KIT" "$VENV/bin/python" -I run.py installed "$PROFILE" --disposable --results "$RESULTS"
keep "shared-site-check" "$SYSTEM_PY" -I -c 'import importlib.util as u; print("flagos_op in the vendor-stack interpreter:", u.find_spec("flagos_op"))'

stop_after installed

say "collect"
mkdir -p "$OUT"
for d in "$RESULTS"/*/; do
  name="$(basename "$d")"
  if [ -d "$d/evidence" ]; then
    mkdir -p "$OUT/$name"
    cp -a "$d/evidence/." "$OUT/$name/"
  fi
done
(cd "$OUT" && find . -type f | wc -l) | tee -a "$LOG"
say "done。原始记录在 $OUT，归档前需替换执行机绝对路径"
grep '^exit\[' "$LOG"
