#!/usr/bin/env python3
"""Ascend 910 稠密组 attention 入口探针（issue #73, 2026-12-08）。

逐入口取证:
  - ``aten::_efficient_attention_forward``（主验收入口, 台账序号 75）
  - ``aten::_scaled_dot_product_efficient_attention``（序号 76）
  - ``aten::_flash_attention_forward``（序号 82）
  - ``aten::_scaled_dot_product_flash_attention``（序号 83）

每项记录: 安装版 schema、原生 NPU 调度（或原始错误）、启用 FlagGems
5.3.5 后的调度/返回值/精度（CPU fp64 参考）、六/四返回值契约、以及
实际模型路由（torch_npu F.sdpa / vLLM-Ascend vendor fused attention）。

用法: python3 probes/ascend910_attention_probe.py
输出: probes/out/ascend910_attention_probe.json
"""
from __future__ import annotations

import argparse
import datetime as _datetime
import json
import math
import os
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = HERE / "out" / "ascend910_attention_probe.json"
DEVICE = os.environ.get("ASCEND_PROBE_DEVICE", "npu:0")
ITEMS = ["env", "schemas", "native", "flaggems", "sdpa_route"]
# 数值判据（预先声明）：attention 输出与 LSE 按 GEMM/乘加放大档
# rel ≤ 5e-2（docs/acceptance.md）；调用成功 ≠ 数值通过。
OUT_REL_MAX = 5e-2
LSE_REL_MAX = 5e-2
REPEATS = 3   # 固定输入重复调用：排除单次偶发/非确定路径


def _torch():
    import torch
    import torch_npu  # noqa: F401
    return torch


def _dt(name: str):
    return {"fp16": _torch().float16, "bf16": _torch().bfloat16,
            "fp32": _torch().float32}[name]


def _rand(shape, name, seed):
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g).to(_dt(name)).to(DEVICE)


def _absrel(got, ref):
    torch = _torch()
    g = got.detach().float().cpu().double()
    r = ref.detach().cpu()
    r = r if r.dtype == torch.float64 else r.float().double()
    if tuple(g.shape) != tuple(r.shape):
        return {"shape_mismatch": [list(g.shape), list(r.shape)]}
    d = (g - r).abs()
    scale = r.abs().max().clamp_min(1e-30)
    return {"max_abs": float(d.max()), "rel": float(d.max() / scale)}


def _numerical(entry: dict) -> dict:
    """按预先声明阈值判定；返回 call_ok / numerical_pass / 误差明细。

    单次结果与重复序列（out_rel_all/lse_rel_all）都记录；重复调用
    全部在阈值内才算数值通过。
    """
    out_all = entry.get("out_rel_all") or [
        (entry.get("out_vs_ref") or {}).get("rel")]
    lse_all = entry.get("lse_rel_all") or [
        (entry.get("lse_vs_ref_natural_log") or {}).get("rel")]
    out_rel = out_all[0] if out_all else None
    lse_rel = lse_all[0] if lse_all else None
    # 复审边界: 四返回值 + output/LSE 数值都必须存在；缺 LSE 不得视为
    # “无需检查”而放行。
    if entry.get("n_returns") != 4 or not entry.get("returns"):
        return {"call_ok": True, "numerical_pass": False,
                "error": "四返回值缺失"}
    if not entry.get("out_dtype") or not entry.get("lse_dtype"):
        return {"call_ok": True, "numerical_pass": False,
                "error": "output/LSE dtype 缺失"}
    if not out_all or any(v is None for v in out_all):
        return {"call_ok": True, "numerical_pass": False,
                "error": "out_vs_ref 缺失"}
    if not lse_all or any(v is None for v in lse_all):
        return {"call_ok": True, "numerical_pass": False,
                "error": "lse_vs_ref 缺失"}
    out_ok = all(v <= OUT_REL_MAX for v in out_all)
    lse_ok = all(v <= LSE_REL_MAX for v in lse_all)
    return {"call_ok": True, "numerical_pass": bool(out_ok and lse_ok),
            "criteria": {"out_rel_max": OUT_REL_MAX,
                         "lse_rel_max": LSE_REL_MAX,
                         "repeat": REPEATS},
            "out_rel": out_rel, "lse_rel": lse_rel,
            "out_rel_all": out_all, "lse_rel_all": lse_all}


def _attn_ref(q, k, v, causal=False, scale=None):
    """BHSD fp64 CPU 参考 → (out, lse 自然对数), lse 形状 (B,H,Sq)。"""
    torch = _torch()
    q64, k64, v64 = (x.detach().float().cpu().double() for x in (q, k, v))
    s = scale if scale is not None else q64.shape[-1] ** -0.5
    scores = torch.einsum("bhid,bhjd->bhij", q64, k64) * s
    if causal:
        sq, sk = scores.shape[-2:]
        i = torch.arange(sq)[:, None]
        j = torch.arange(sk)[None, :]
        scores = scores.masked_fill(j > i + (sk - sq), float("-inf"))
    lse = torch.logsumexp(scores, -1)
    out = torch.einsum("bhij,bhjd->bhid", torch.softmax(scores, -1), v64)
    return out, lse


def _t(x):
    torch = _torch()
    if isinstance(x, torch.Tensor):
        return {"shape": list(x.shape), "dtype": str(x.dtype),
                "stride": list(x.stride())}
    return x


def item_env():
    torch = _torch()
    import importlib.metadata as md
    import platform

    def ver(n):
        try:
            return md.version(n)
        except Exception:  # noqa: BLE001
            return None

    smi = subprocess.run(["npu-smi", "info"], capture_output=True,
                         text=True, timeout=30).stdout
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_npu": __import__("torch_npu").__version__,
        "triton": ver("triton") or __import__("triton").__version__,
        "flag_gems": ver("flag-gems") or ver("flag_gems")
        or getattr(__import__("flag_gems"), "__version__", None),
        "device": DEVICE,
        "device_name": torch.npu.get_device_name(torch.device(DEVICE)),
        "npu_smi_header": [ln.strip(" +|") for ln in
                           smi.splitlines()[:8] if ln.strip()],
    }


def item_schemas():
    torch = _torch()
    out = {}
    for op in ("_efficient_attention_forward",
               "_scaled_dot_product_efficient_attention",
               "_flash_attention_forward",
               "_scaled_dot_product_flash_attention"):
        out[op] = str(getattr(torch.ops.aten, op).default._schema)
    out["F.scaled_dot_product_attention"] = (
        "torch.nn.functional.scaled_dot_product_attention(query, key, value, "
        "attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, "
        "enable_gqa=False)")
    out["torch_npu.npu_fusion_attention"] = (
        "torch_npu.npu_fusion_attention(query, key, value, head_num, "
        "input_layout, pse=None, ...) -> (attention_out, softmax_max, "
        "softmax_sum, softmax_out, seed, offset, numels)")
    return out


def _call_efficient_entry(q, k, v, **kwargs):
    torch = _torch()
    qb, kb, vb = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    return torch.ops.aten._efficient_attention_forward(
        qb, kb, vb, kwargs.get("bias"), None, None,
        kwargs.get("max_q"), kwargs.get("max_k"),
        kwargs.get("dropout_p", 0.0), kwargs.get("custom_mask_type", 0),
        kwargs.get("compute_log_sumexp", True), scale=kwargs.get("scale"))


def _run_efficient_forward(call):
    torch = _torch()
    out = {"schema": str(torch.ops.aten._efficient_attention_forward.default._schema)}
    B, H, S, D = 2, 4, 64, 32
    cases = {}
    for dn in ("fp16", "bf16", "fp32"):
        q = _rand((B, H, S, D), dn, 100 + len(dn))
        k = _rand((B, H, S, D), dn, 200 + len(dn))
        v = _rand((B, H, S, D), dn, 300 + len(dn))
        try:
            raw = call(q, k, v)
            ref_out, ref_lse = _attn_ref(q, k, v)
            cases[f"base_{dn}"] = {
                "ok": True, "n_returns": len(raw),
                "returns": [_t(x) for x in raw],
                "out_vs_ref": _absrel(raw[0].transpose(1, 2), ref_out),
                "lse_vs_ref_natural_log": _absrel(
                    raw[1].float().cpu().double(), ref_lse),
                "max_seqlen": [int(raw[4]), int(raw[5])],
                "max_seqlen_expected": [S, S],
                "philox_seed": _t(raw[2]), "philox_offset": _t(raw[3]),
            }
        except Exception as e:  # noqa: BLE001
            cases[f"base_{dn}"] = {
                "ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}
    # causal（有效 mask 判别）
    q = _rand((B, H, S, D), "fp16", 401)
    k = _rand((B, H, S, D), "fp16", 402)
    v = _rand((B, H, S, D), "fp16", 403)
    try:
        raw = call(q, k, v, custom_mask_type=1)
        ref_out, _ = _attn_ref(q, k, v, causal=True)
        cases["causal_top_left"] = {
            "ok": True, "out_vs_ref": _absrel(raw[0].transpose(1, 2),
                                              ref_out)}
    except Exception as e:  # noqa: BLE001
        cases["causal_top_left"] = {"ok": False,
                                    "error": f"{type(e).__name__}: "
                                             f"{str(e)[:300]}"}
    # 非方阵 / GQA
    for tag, (hq, hkv, sq, sk) in {
            "sq128_sk256": (4, 4, 128, 256),
            "gqa_h8_kv2": (8, 2, 64, 64),
    }.items():
        q = _rand((B, hq, sq, D), "fp16", 500 + sq)
        k = _rand((B, hkv, sk, D), "fp16", 600 + sk)
        v = _rand((B, hkv, sk, D), "fp16", 700 + sk)
        try:
            raw = call(q, k, v)
            ref_out, _ = _attn_ref(q, k, v)
            cases[tag] = {
                "ok": True,
                "q_shape": list(q.shape), "k_shape": list(k.shape),
                "out_raw_shape": list(raw[0].shape),
                "out_vs_ref": _absrel(raw[0].transpose(1, 2), ref_out),
                "max_seqlen": [int(raw[4]), int(raw[5])],
            }
        except Exception as e:  # noqa: BLE001
            cases[tag] = {"ok": False,
                          "q_shape": list(q.shape), "k_shape": list(k.shape),
                          "error": f"{type(e).__name__}: {str(e)[:300]}"}
    out["cases"] = cases
    return out


def item_native():
    torch = _torch()
    out = {}
    out["_efficient_attention_forward"] = _run_efficient_forward(
        _call_efficient_entry)

    # _scaled_dot_product_efficient_attention（BHSD 契约）
    q = _rand((2, 4, 64, 32), "fp16", 800)
    k = _rand((2, 4, 64, 32), "fp16", 801)
    v = _rand((2, 4, 64, 32), "fp16", 802)
    try:
        raw = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, k, v, None, True, 0.0, False)
        out["_scaled_dot_product_efficient_attention"] = {
            "ok": True, "n_returns": len(raw), "returns": [_t(x) for x in raw]}
    except Exception as e:  # noqa: BLE001
        out["_scaled_dot_product_efficient_attention"] = {
            "ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}

    # _flash_attention_forward（BHSD 原生契约）
    try:
        raw = torch.ops.aten._flash_attention_forward(
            q, k, v, None, None, 64, 64, 0.0, False, False)
        out["_flash_attention_forward"] = {
            "ok": True, "n_returns": len(raw), "returns": [_t(x) for x in raw]}
    except Exception as e:  # noqa: BLE001
        out["_flash_attention_forward"] = {
            "ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}

    # _scaled_dot_product_flash_attention
    try:
        raw = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, False, False)
        out["_scaled_dot_product_flash_attention"] = {
            "ok": True, "n_returns": len(raw), "returns": [_t(x) for x in raw]}
    except Exception as e:  # noqa: BLE001
        out["_scaled_dot_product_flash_attention"] = {
            "ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}

    # 实际模型路由: F.sdpa 在 NPU 上的落点（CANN fused attention）
    q = _rand((2, 4, 64, 32), "fp16", 900)
    k = _rand((2, 4, 64, 32), "fp16", 901)
    v = _rand((2, 4, 64, 32), "fp16", 902)
    try:
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        ref, _ = _attn_ref(q, k, v)
        out["F_sdpa_native"] = {"ok": True, "out_vs_ref": _absrel(y, ref),
                                "out_shape": list(y.shape)}
    except Exception as e:  # noqa: BLE001
        out["F_sdpa_native"] = {"ok": False,
                                "error": f"{type(e).__name__}: {str(e)[:300]}"}
    return out


def item_flaggems():
    torch = _torch()
    import flag_gems
    flag_gems.enable()
    out = {"enabled": True, "flag_gems_version":
           getattr(flag_gems, "__version__", None)}
    out["_efficient_attention_forward"] = _run_efficient_forward(
        _call_efficient_entry)

    q = _rand((2, 4, 64, 32), "fp16", 1000)
    k = _rand((2, 4, 64, 32), "fp16", 1001)
    v = _rand((2, 4, 64, 32), "fp16", 1002)
    # _scaled_dot_product_efficient_attention（round-trip：输出/LSE/返回值）
    for dn in ("fp16", "bf16", "fp32"):
        q = _rand((2, 4, 64, 32), dn, 1000)
        k = _rand((2, 4, 64, 32), dn, 1001)
        v = _rand((2, 4, 64, 32), dn, 1002)
        try:
            raws = [torch.ops.aten._scaled_dot_product_efficient_attention(
                q, k, v, None, True, 0.0, False) for _ in range(REPEATS)]
            raw = raws[0]
            ref, ref_lse = _attn_ref(q, k, v)
            out_rels = [_absrel(r[0], ref)["rel"] for r in raws]
            lse_rels = [_absrel(r[1].float().cpu().double(),
                                ref_lse)["rel"] for r in raws]
            entry = {
                "repeat": REPEATS,
                "n_returns": len(raw), "returns": [_t(x) for x in raw],
                "out_dtype": str(raw[0].dtype),
                "lse_dtype": str(raw[1].dtype),
                "out_vs_ref": {"rel": out_rels[0],
                               "max_abs": _absrel(raw[0], ref)["max_abs"]},
                "out_rel_all": out_rels, "lse_rel_all": lse_rels,
                "lse_vs_ref_natural_log": {
                    "rel": lse_rels[0],
                    "max_abs": _absrel(raw[1].float().cpu().double(),
                                       ref_lse)["max_abs"]},
                "lse_vs_ref_log2": _absrel(
                    raw[1].float().cpu().double(), ref_lse / math.log(2)),
            }
            entry.update(_numerical(entry))
            entry["ok"] = entry["numerical_pass"]
            out[f"_scaled_dot_product_efficient_attention/{dn}"] = entry
        except Exception as e:  # noqa: BLE001
            out[f"_scaled_dot_product_efficient_attention/{dn}"] = {
                "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    # causal 判别
    try:
        q = _rand((2, 4, 64, 32), "fp16", 1010)
        k = _rand((2, 4, 64, 32), "fp16", 1011)
        v = _rand((2, 4, 64, 32), "fp16", 1012)
        raws = [torch.ops.aten._scaled_dot_product_efficient_attention(
            q, k, v, None, True, 0.0, True) for _ in range(REPEATS)]
        raw = raws[0]
        ref, ref_lse = _attn_ref(q, k, v, causal=True)
        out_rels = [_absrel(r[0], ref)["rel"] for r in raws]
        lse_rels = [_absrel(r[1].float().cpu().double(),
                            ref_lse)["rel"] for r in raws]
        entry = {
            "repeat": REPEATS,
            "n_returns": len(raw), "returns": [_t(x) for x in raw],
            "out_dtype": str(raw[0].dtype),
            "lse_dtype": str(raw[1].dtype),
            "out_vs_ref": {"rel": out_rels[0],
                           "max_abs": _absrel(raw[0], ref)["max_abs"]},
            "out_rel_all": out_rels, "lse_rel_all": lse_rels,
            "lse_vs_ref_natural_log": {
                "rel": lse_rels[0],
                "max_abs": _absrel(raw[1].float().cpu().double(),
                                   ref_lse)["max_abs"]},
        }
        entry.update(_numerical(entry))
        entry["ok"] = entry["numerical_pass"]
        out["_scaled_dot_product_efficient_attention/causal"] = entry
    except Exception as e:  # noqa: BLE001
        out["_scaled_dot_product_efficient_attention/causal"] = {
            "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}

    # 两个 flash 入口
    per_dtype = {}
    for key, entry in out.items():
        if key.startswith("_scaled_dot_product_efficient_attention/"):
            per_dtype[key.split("/", 1)[1]] = {
                "ok": entry.get("ok"), "out_rel": entry.get("out_rel"),
                "lse_rel": entry.get("lse_rel"),
                "call_ok": entry.get("call_ok")}
    out["support_scope"] = {
        "criteria": {"out_rel_max": OUT_REL_MAX,
                     "lse_rel_max": LSE_REL_MAX},
        "per_dtype": per_dtype,
        "supported": sorted(k for k, v in per_dtype.items() if v["ok"]),
        "failed": sorted(k for k, v in per_dtype.items() if not v["ok"]),
    }

    for op in ("_flash_attention_forward",
               "_scaled_dot_product_flash_attention"):
        q = _rand((2, 4, 64, 32), "fp16", 1100)
        k = _rand((2, 4, 64, 32), "fp16", 1101)
        v = _rand((2, 4, 64, 32), "fp16", 1102)
        try:
            raw = (torch.ops.aten._flash_attention_forward(
                q, k, v, None, None, 64, 64, 0.0, False, False)
                if op == "_flash_attention_forward"
                else torch.ops.aten._scaled_dot_product_flash_attention(
                    q, k, v, 0.0, False, False))
            out[op] = {"ok": True, "n_returns": len(raw),
                       "returns": [_t(x) for x in raw]}
        except Exception as e:  # noqa: BLE001
            out[op] = {"ok": False,
                       "error": f"{type(e).__name__}: {str(e)[:400]}"}
    return out


def item_sdpa_route():
    """实际模型路由: torch_npu F.sdpa 与 vLLM-Ascend vendor API 映射。"""
    torch = _torch()
    out = {}
    q = _rand((2, 4, 64, 32), "fp16", 1200)
    k = _rand((2, 4, 64, 32), "fp16", 1201)
    v = _rand((2, 4, 64, 32), "fp16", 1202)
    try:
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        ref, _ = _attn_ref(q, k, v)
        out["F_sdpa"] = {"ok": True, "out_vs_ref": _absrel(y, ref)}
    except Exception as e:  # noqa: BLE001
        out["F_sdpa"] = {"ok": False,
                         "error": f"{type(e).__name__}: {str(e)[:300]}"}
    # torch_npu 厂商融合 API 直调（vLLM-Ascend attention backend 使用）
    import torch_npu as torch_npu_ops
    try:
        # CANN 融合 API 4D 布局: BNSD（BHSD 输入直传, 仅声明布局）。
        fn = getattr(torch_npu_ops, "npu_fusion_attention", None)
        if fn is None:
            out["npu_fusion_attention"] = {"ok": False, "error": "API 缺失"}
        else:
            res = fn(q, k, v, q.shape[1], "BNSD", None, None, None,
                     1.0 / q.shape[-1] ** 0.5, 1.0)
            ref, _ = _attn_ref(q, k, v)
            out["npu_fusion_attention"] = {
                "ok": True,
                "n_returns": len(res),
                "returns": [_t(x) for x in res],
                "out_vs_ref": _absrel(res[0], ref),
            }
    except Exception as e:  # noqa: BLE001
        out["npu_fusion_attention"] = {"ok": False,
                                       "error": f"{type(e).__name__}: {str(e)[:300]}"}
    # 源码映射: vLLM-Ascend attention backend 调用链
    files = []
    base = Path("/vllm-workspace/vllm-ascend/vllm_ascend/attention")
    if base.is_dir():
        for p in sorted(base.rglob("*.py")):
            txt = p.read_text(errors="ignore")
            if "npu_fusion_attention" in txt or "npu_fused_infer_attention" in txt:
                files.append(str(p))
    out["vllm_ascend_vendor_api_files"] = files[:10]
    return out


ITEM_FUNCS = {
    "env": item_env,
    "schemas": item_schemas,
    "native": item_native,
    "flaggems": item_flaggems,
    "sdpa_route": item_sdpa_route,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--item", choices=ITEMS, default=None)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if args.item:
        try:
            print("PROBE_JSON " + json.dumps(
                {"item": args.item, "result": ITEM_FUNCS[args.item]()},
                ensure_ascii=False))
            return 0
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print("PROBE_JSON " + json.dumps(
                {"item": args.item, "error": traceback.format_exc()[-1200:]},
                ensure_ascii=False))
            return 1

    payload = {
        "schema": 1,
        "op": "ascend910-attention-entries",
        "issues": [73],
        "device": DEVICE,
        "collected_at": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            capture_output=True, text=True).stdout.strip(),
        "items": {},
    }
    failed = 0
    for name in ITEMS:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--item", name],
            cwd=ROOT, capture_output=True, text=True, timeout=1800)
        line = [ln for ln in proc.stdout.splitlines()
                if ln.startswith("PROBE_JSON ")]
        rec = json.loads(line[-1][len("PROBE_JSON "):]) if line else {
            "item": name, "error": (proc.stderr or proc.stdout)[-1500:]}
        rec["rc"] = proc.returncode
        payload["items"][name] = rec
        failed += proc.returncode != 0
        print(f"[{name}] rc={proc.returncode}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"saved -> {out} (failed items: {failed})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
