#!/usr/bin/env bash
# Regenerate every diagnostic output in this directory from the scripts stored next to it.
# Not a kit step. Each probe runs in its own process on one card.
#
# Usage: PY=<python with the vendor stack> regen_diagnostics.sh [this directory] [candidate source root]
#   CUDA_VISIBLE_DEVICES selects the card; logical cuda:0 must be the intended physical card.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
A=${1:-$HERE}
SRC=${2:?candidate source root (fixed commit 58a5d02, extracted from the kit) is required}
PY=${PY:?set PY to the interpreter that has torch, torch_xmlir and flag_gems}
PY=$(command -v "$PY" || echo "$PY")
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES}
export FLAGOS_OP_DISABLE=1
hdr() {
  echo "# $(date -Iseconds) | CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES | interpreter: $PY (-I) | one process per probe | logical cuda:0 = physical XPU2 in this run"
}
run() { timeout -s KILL 300 "$PY" -I "$@" 2>&1 | grep -v -E "SYMBOL_REWRITE|XCCL "; }
# git diff --check rejects a blank line at EOF: drop trailing blank lines from every output.
finish() { "$PY" -I -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); p.write_bytes(p.read_bytes().rstrip(b"\n")+b"\n")' "$1"; }


echo "== embedding-native"; { hdr; echo "# candidate source root: $SRC"; run "$A/embedding-native/native_embedding_scale_grad_by_freq.py" cuda:0; } > "$A/embedding-native/native_embedding_scale_grad_by_freq.txt"; finish "$A/embedding-native/native_embedding_scale_grad_by_freq.txt"
echo "== layernorm-negative"; { hdr; echo "# candidate source root: $SRC"; run "$A/layernorm-negative/layernorm_negative_exception_type.py" "$SRC" cuda:0; } > "$A/layernorm-negative/layernorm_negative_exception_type.txt"; finish "$A/layernorm-negative/layernorm_negative_exception_type.txt"
echo "== spmm-backward"; { hdr; echo "# candidate source root: $SRC"; run "$A/spmm-backward/spmm_consumer_repro.py" "$SRC" cuda:0; } > "$A/spmm-backward/spmm_consumer_repro.txt"; finish "$A/spmm-backward/spmm_consumer_repro.txt"
{ hdr; echo "# candidate source root: $SRC"; run "$A/spmm-backward/spmm_autograd_engine_trace.py" "$SRC" cuda:0; } > "$A/spmm-backward/spmm_autograd_engine_trace.txt"; finish "$A/spmm-backward/spmm_autograd_engine_trace.txt"
echo "== pure-stack"
{ hdr; for c in contiguous_copy transpose2d copy_into_transposed_view permute3d index_select index_add_small index_add_small_alpha index_add_func index_add_large index_add_col; do run "$A/pure-stack/native_copy_probe.py" "$c" cuda:0 | tail -1; done; } > "$A/pure-stack/native_copy_and_index_add_probes.txt"; finish "$A/pure-stack/native_copy_and_index_add_probes.txt"
{ hdr; echo "# CUDA_LAUNCH_BLOCKING=1"; for c in sparse_mask index_select_plain index_select_gems permute_contiguous copy_t_gems; do CUDA_LAUNCH_BLOCKING=1 run "$A/pure-stack/pure_stack_probe.py" "$c" cuda:0 | grep -E "^\[|^case=|^grad_fn|UNIMPLEMENTED|kbool" | cut -c1-330; echo; done; } > "$A/pure-stack/pure_stack_probes.txt"; finish "$A/pure-stack/pure_stack_probes.txt"
{ echo "# $(date -Iseconds) | check_env.py --device p800-kunlunxin inside the FlagGems 5.0 container (candidate source at 58a5d02)"; run "$SRC/scripts/check_env.py" --device p800-kunlunxin; echo "rc=${PIPESTATUS[0]}"; } > "$A/p800-kunlunxin_lock_vs_gems5_container.txt"; finish "$A/p800-kunlunxin_lock_vs_gems5_container.txt"
wc -l "$A"/*/*.txt
