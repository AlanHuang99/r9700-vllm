"""Decode lab for Qwen3 at batch 1: int8 weights, fused Triton kernels, one captured graph per token.

Per layer six launches: norm+QKV product, per-head norm+rotary+cache write, attention, output product
+residual, norm+gate/up product, SiLU-gate+down product+residual. The whole step (embedding lookup to
next-token choice) is captured once and replayed, with the token and position kept on the device.
Use: python -m r9700_vllm.lab.qwen3_lab MODEL_DIR [--tokens 256] (on the card, in the vLLM image).
"""
import argparse
import json
import time

import torch
import triton

from r9700_vllm.kernels import w8a16
from r9700_vllm.lab import kernels as K
from r9700_vllm.lab import qwen3_ref as ref


class Qwen3Lab:
    def __init__(self, cfg: ref.Qwen3Config, w: dict, max_len: int = 2048, dtype=torch.bfloat16, block_n: int = 4,
                 block_k: int = 512, tiles: dict | None = None):
        self.cfg, self.max_len, self.dtype = cfg, max_len, dtype
        # Tile per weight product: (rows per program, columns per loop step, warps); tune.py finds them on the card.
        self.tiles = {name: (block_n, block_k, 4) for name in ("qkv", "o", "gu", "down", "head")}
        self.tiles.update({name: tuple(t) for name, t in (tiles or {}).items()})
        dev = w["model.embed_tokens.weight"].device
        self.dev = dev
        self.embed = w["model.embed_tokens.weight"].to(dtype)
        head = w.get("lm_head.weight", w["model.embed_tokens.weight"])
        self.head_q, self.head_s = w8a16.quantize_per_channel(head)
        self.final_norm = w["model.norm.weight"].to(dtype)
        self.layers = []
        for i in range(cfg.layers):
            p = f"model.layers.{i}."
            qkv = torch.cat([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"], w[p + "self_attn.v_proj.weight"]])
            gu = torch.cat([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]])
            self.layers.append({
                "qkv": w8a16.quantize_per_channel(qkv), "o": w8a16.quantize_per_channel(w[p + "self_attn.o_proj.weight"]),
                "gu": w8a16.quantize_per_channel(gu), "down": w8a16.quantize_per_channel(w[p + "mlp.down_proj.weight"]),
                "n1": w[p + "input_layernorm.weight"].to(dtype), "n2": w[p + "post_attention_layernorm.weight"].to(dtype),
                "qn": w[p + "self_attn.q_norm.weight"].to(dtype), "kn": w[p + "self_attn.k_norm.weight"].to(dtype),
            })
        cos, sin = ref.rope_tables(cfg, max_len, dev)
        self.cos, self.sin = cos.contiguous(), sin.contiguous()
        hd, kvh = cfg.head_dim, cfg.kv_heads
        self.kc = torch.zeros((cfg.layers, kvh, max_len, hd), dtype=dtype, device=dev)
        self.vc = torch.zeros_like(self.kc)
        self.token = torch.zeros((), dtype=torch.long, device=dev)
        self.pos = torch.zeros((), dtype=torch.int32, device=dev)
        self.x = torch.zeros(cfg.hidden, dtype=dtype, device=dev)
        self.qkv = torch.zeros((cfg.heads + 2 * kvh) * hd, dtype=dtype, device=dev)
        self.q = torch.zeros(cfg.heads * hd, dtype=dtype, device=dev)
        self.att = torch.zeros(cfg.heads * hd, dtype=dtype, device=dev)
        self.gu = torch.zeros(2 * cfg.intermediate, dtype=dtype, device=dev)
        self.logits = torch.zeros(cfg.vocab, dtype=torch.float32, device=dev)
        self.graph = None

    def _norm_w8(self, name, x, g, q, s, y):
        n, k = q.shape
        bn, bk, nw = self.tiles[name]
        K.norm_w8_kernel[(triton.cdiv(n, bn),)](x, g, q, s, y, n, k, self.cfg.eps, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw)

    def _w8_res(self, name, a, q, s, r, silu):
        n, k = q.shape
        bn, bk, nw = self.tiles[name]
        K.w8_residual_kernel[(triton.cdiv(n, bn),)](a, q, s, r, n, k, SILU_GATE=silu, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw)

    def step(self):
        """One token: reads self.token and self.pos, leaves next-token logits in self.logits."""
        c = self.cfg
        self.x.copy_(self.embed.index_select(0, self.token.view(1)).view(-1))
        for i, L in enumerate(self.layers):
            self._norm_w8("qkv", self.x, L["n1"], *L["qkv"], self.qkv)
            K.qkv_post_kernel[(c.heads + 2 * c.kv_heads,)](
                self.qkv, L["qn"], L["kn"], self.cos, self.sin, self.pos, self.q, self.kc[i], self.vc[i],
                HEADS=c.heads, KV_HEADS=c.kv_heads, HD=c.head_dim, MAX_LEN=self.max_len, eps=c.eps)
            K.decode_attn_kernel[(c.heads,)](self.q, self.kc[i], self.vc[i], self.pos, self.att, self.max_len,
                                             c.head_dim ** -0.5, GROUP=c.heads // c.kv_heads, HD=c.head_dim, BLOCK_T=64)
            self._w8_res("o", self.att, *L["o"], self.x, False)
            self._norm_w8("gu", self.x, L["n2"], *L["gu"], self.gu)
            self._w8_res("down", self.gu, *L["down"], self.x, True)
        self._norm_w8("head", self.x, self.final_norm, self.head_q, self.head_s, self.logits)

    def _advance(self):
        self.step()
        self.token.copy_(self.logits.argmax())
        self.pos.add_(1)

    def capture(self):
        """Capture one whole step (with argmax and position update) as a graph."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        saved = (self.token.clone(), self.pos.clone())
        with torch.cuda.stream(stream):
            self._advance()  # compiles the kernels outside capture
        torch.cuda.current_stream().wait_stream(stream)
        self.token.copy_(saved[0])
        self.pos.copy_(saved[1])
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._advance()
        self.token.copy_(saved[0])
        self.pos.copy_(saved[1])

    def prime(self, prompt: list[int]) -> None:
        """Feed the prompt one token at a time (eagerly); the last prompt token is left for the first step."""
        self.pos.zero_()
        for t in prompt[:-1]:
            self.token.fill_(t)
            self.step()
            self.pos.add_(1)
        self.token.fill_(prompt[-1])

    def run(self, n: int) -> list[int]:
        """n greedy steps (graph replays when captured); returns the generated token ids."""
        out = []
        for _ in range(n):
            if self.graph is not None:
                self.graph.replay()
            else:
                self._advance()
            out.append(self.token.clone())
        return [int(t) for t in torch.stack(out).tolist()]


def load(model_dir: str, device: str, dtype=torch.bfloat16):
    """Config and weights of a Hugging Face Qwen3 folder (one model.safetensors or several shards)."""
    from pathlib import Path

    from safetensors.torch import load_file
    cfg = ref.Qwen3Config.from_hf(json.load(open(f"{model_dir}/config.json")))
    w = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        w.update({k: v.to(device=device, dtype=dtype) for k, v in load_file(str(f)).items()})
    return cfg, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--block-n", type=int, default=4)
    ap.add_argument("--block-k", type=int, default=512)
    ap.add_argument("--tiles", help="JSON file from tune.py: shape name -> bn, bk, nw")
    args = ap.parse_args()
    cfg, w = load(args.model_dir, "cuda")
    tiles = None
    if args.tiles:
        tiles = {name: (t["bn"], t["bk"], t["nw"]) for name, t in json.load(open(args.tiles)).items()}
    lab = Qwen3Lab(cfg, w, block_n=args.block_n, block_k=args.block_k, tiles=tiles)
    print(json.dumps({"tiles": lab.tiles}), flush=True)
    prompt = [151643, 785, 6722, 315, 9625, 374]
    # Correctness: lab logits for the prompt's last position against the reference on dequantized weights.
    deq = dict(w)
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            q, s = w8a16.quantize_per_channel(w[p + name + ".weight"])
            deq[p + name + ".weight"] = (q.float() * s[:, None]).to(w[p + name + ".weight"].dtype)
    q, s = w8a16.quantize_per_channel(w["model.embed_tokens.weight"])
    deq["lm_head.weight"] = (q.float() * s[:, None]).to(torch.bfloat16)
    ref_logits = ref.forward(cfg, deq, torch.tensor(prompt, device="cuda"))[-1]
    lab.pos.zero_()
    for t in prompt:
        lab.token.fill_(t)
        lab.step()
        lab.pos.add_(1)
    diff = (lab.logits - ref_logits).abs().max().item()
    print(json.dumps({"test": "correctness", "max_abs_logit_diff": round(diff, 4), "logit_scale": round(ref_logits.abs().max().item(), 2),
                      "same_argmax": bool(lab.logits.argmax() == ref_logits.argmax())}), flush=True)
    for mode in ("eager", "graph"):
        if mode == "graph":
            lab.capture()
        lab.prime(prompt)
        lab.run(8)
        lab.prime(prompt)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        toks = lab.run(args.tokens)
        el = time.monotonic() - t0
        print(json.dumps({"test": "decode", "mode": mode, "tokens": args.tokens, "seconds": round(el, 4),
                          "tok_s": round(args.tokens / el, 1), "first_tokens": toks[:8]}), flush=True)


if __name__ == "__main__":
    main()
