#!/usr/bin/env python3
"""Create a small, fixed-random-weight Gemma3n checkpoint for real vLLM C2.

This uses the installed Transformers architecture, without altering its forward.
It tests engine integration, not pretrained model quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# tyf-2026-11-04-fix; tyf <tyanfeng@mail.ustc.edu.cn>


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261104)
    ap.add_argument("--arch", choices=("gemma3n", "llama", "gpt2"),
                    default="gemma3n")
    ap.add_argument("--gemma3n-head-dim", type=int, choices=(64, 128), default=64,
                    help="128 selects a wider 8-query/4-KV-head Gemma3n for SUPA")
    args = ap.parse_args()
    if args.arch != "gemma3n" and args.gemma3n_head_dim != 64:
        ap.error("--gemma3n-head-dim requires gemma3n")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("--out must be empty; existing checkpoints are never overwritten")

    import torch
    import transformers
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.arch == "gemma3n":
        from transformers import Gemma3nTextConfig
        from transformers.models.gemma3n.modeling_gemma3n import (
            Gemma3nForCausalLM,
        )

        config = Gemma3nTextConfig(
            vocab_size=256, vocab_size_per_layer_input=256,
            hidden_size=256, hidden_size_per_layer_input=32,
            intermediate_size=512, num_hidden_layers=2,
            num_attention_heads=args.gemma3n_head_dim // 16,
            num_key_value_heads=args.gemma3n_head_dim // 32, head_dim=args.gemma3n_head_dim,
            max_position_embeddings=256, sliding_window=128,
            layer_types=["full_attention", "full_attention"],
            num_kv_shared_layers=0, altup_num_inputs=4, laurel_rank=16,
            activation_sparsity_pattern=[0.0, 0.0],
            tie_word_embeddings=True,
        )
        model = Gemma3nForCausalLM(config).eval()
    elif args.arch == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM

        config = LlamaConfig(
            vocab_size=256, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=4, max_position_embeddings=256,
            bos_token_id=1, eos_token_id=2, pad_token_id=3,
        )
        model = LlamaForCausalLM(config).eval()
    else:
        from transformers import GPT2Config, GPT2LMHeadModel

        config = GPT2Config(
            vocab_size=256, n_embd=128, n_layer=2, n_head=4,
            n_positions=256, bos_token_id=1, eos_token_id=2,
            pad_token_id=3,
        )
        model = GPT2LMHeadModel(config).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    # Transformers 4.57 save_pretrained applies a multimodal name-conversion
    # regex to this text-only class (even inside per_layer_model_projection).
    # Serialize the original text state_dict names instead, as expected by
    # vLLM 0.13. Tensor values and the model forward stay intact. The tied
    # lm_head is omitted because vLLM uses embed_tokens for output projection.
    from safetensors.torch import save_file
    weights_path = args.out / "model.safetensors"
    weights = {k: v.contiguous() for k, v in model.state_dict().items()
               if not (args.arch in ("gemma3n", "gpt2")
                       and k == "lm_head.weight")}
    save_file(weights, weights_path, metadata={"format": "pt"})
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(args.out.iterdir()) if p.is_file()}
    manifest = {
        "architecture": type(model).__name__,
        "weights": "fixed random, NOT pretrained", "seed": args.seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "checkpoint_serialization": (
            "original text state_dict names; tied lm_head.weight omitted"
            if args.arch in ("gemma3n", "gpt2") else "transformers state_dict"
        ),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": files,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
