"""Processor-only check of the decode lab's fused kernels on a tiny random Qwen3 (Triton interpreter, float32)."""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import torch

from r9700_vllm.kernels import w8a16
from r9700_vllm.lab import qwen3_lab, qwen3_ref as ref


def tiny():
    cfg = ref.Qwen3Config(hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, intermediate=96, vocab=97, rope_theta=10000.0, eps=1e-6)
    g = torch.Generator().manual_seed(5)
    r = lambda *s, scale=0.08: torch.randn(*s, generator=g) * scale  # noqa: E731
    w = {"model.embed_tokens.weight": r(cfg.vocab, cfg.hidden, scale=0.5), "model.norm.weight": 1 + r(cfg.hidden)}
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        w |= {p + "self_attn.q_proj.weight": r(cfg.heads * cfg.head_dim, cfg.hidden), p + "self_attn.k_proj.weight": r(cfg.kv_heads * cfg.head_dim, cfg.hidden),
              p + "self_attn.v_proj.weight": r(cfg.kv_heads * cfg.head_dim, cfg.hidden), p + "self_attn.o_proj.weight": r(cfg.hidden, cfg.heads * cfg.head_dim),
              p + "mlp.gate_proj.weight": r(cfg.intermediate, cfg.hidden), p + "mlp.up_proj.weight": r(cfg.intermediate, cfg.hidden),
              p + "mlp.down_proj.weight": r(cfg.hidden, cfg.intermediate), p + "input_layernorm.weight": 1 + r(cfg.hidden),
              p + "post_attention_layernorm.weight": 1 + r(cfg.hidden), p + "self_attn.q_norm.weight": 1 + r(cfg.head_dim),
              p + "self_attn.k_norm.weight": 1 + r(cfg.head_dim)}
    return cfg, w


def dequantized(cfg, w):
    d = dict(w)
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            q, s = w8a16.quantize_per_channel(w[p + n + ".weight"])
            d[p + n + ".weight"] = q.float() * s[:, None]
    q, s = w8a16.quantize_per_channel(w["model.embed_tokens.weight"])
    d["lm_head.weight"] = q.float() * s[:, None]
    return d


def test_fused_step_matches_reference_on_every_position():
    cfg, w = tiny()
    lab = qwen3_lab.Qwen3Lab(cfg, w, max_len=32, dtype=torch.float32, block_n=4, block_k=32)
    ids = [3, 17, 42, 8, 91, 55, 2]
    want = ref.forward(cfg, dequantized(cfg, w), torch.tensor(ids))
    lab.pos.zero_()
    for t, row in zip(ids, want):
        lab.token.fill_(t)
        lab.step()
        torch.testing.assert_close(lab.logits, row, rtol=1e-3, atol=1e-3)
        lab.pos.add_(1)
