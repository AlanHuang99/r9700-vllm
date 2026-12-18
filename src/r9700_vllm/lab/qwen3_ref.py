"""Reference Qwen3 forward pass in plain PyTorch (any device, any float dtype), batch 1.

It is the correctness yardstick for the decode lab's fused kernels. Weights are a dict of tensors with
the Hugging Face names (model.layers.{i}.self_attn.q_proj.weight, ...); the output head is tied to the
input embedding when lm_head.weight is absent.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Qwen3Config:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    rope_theta: float
    eps: float

    @classmethod
    def from_hf(cls, c: dict) -> "Qwen3Config":
        return cls(c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"],
                   c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"], c["intermediate_size"],
                   c["vocab_size"], float(c["rope_theta"]), float(c["rms_norm_eps"]))


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def rope_tables(cfg: Qwen3Config, max_len: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=device, dtype=torch.float32) / cfg.head_dim))
    ang = torch.arange(max_len, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return torch.cos(ang), torch.sin(ang)  # (max_len, head_dim // 2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (..., seq, head_dim); neox style: rotate the two halves.
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


def forward(cfg: Qwen3Config, w: dict, ids: torch.Tensor) -> torch.Tensor:
    """Full causal forward over a 1-D token sequence; returns logits (seq, vocab) in float32."""
    seq = ids.shape[0]
    x = w["model.embed_tokens.weight"][ids]
    cos, sin = rope_tables(cfg, seq, x.device)
    group = cfg.heads // cfg.kv_heads
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        h = rms_norm(x, w[p + "input_layernorm.weight"], cfg.eps)
        q = (h @ w[p + "self_attn.q_proj.weight"].T).view(seq, cfg.heads, cfg.head_dim)
        k = (h @ w[p + "self_attn.k_proj.weight"].T).view(seq, cfg.kv_heads, cfg.head_dim)
        v = (h @ w[p + "self_attn.v_proj.weight"].T).view(seq, cfg.kv_heads, cfg.head_dim)
        q = rms_norm(q, w[p + "self_attn.q_norm.weight"], cfg.eps).transpose(0, 1)
        k = rms_norm(k, w[p + "self_attn.k_norm.weight"], cfg.eps).transpose(0, 1)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        v = v.transpose(0, 1)
        k = k.repeat_interleave(group, dim=0)
        v = v.repeat_interleave(group, dim=0)
        att = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
        o = att.transpose(0, 1).reshape(seq, cfg.heads * cfg.head_dim).to(x.dtype)
        x = x + o @ w[p + "self_attn.o_proj.weight"].T
        h = rms_norm(x, w[p + "post_attention_layernorm.weight"], cfg.eps)
        g = h @ w[p + "mlp.gate_proj.weight"].T
        u = h @ w[p + "mlp.up_proj.weight"].T
        x = x + (torch.nn.functional.silu(g.float()) * u.float()).to(x.dtype) @ w[p + "mlp.down_proj.weight"].T
    x = rms_norm(x, w["model.norm.weight"], cfg.eps)
    head = w.get("lm_head.weight", w["model.embed_tokens.weight"])
    return (x.float() @ head.float().T)
