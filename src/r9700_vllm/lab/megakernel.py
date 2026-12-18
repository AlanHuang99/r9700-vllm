"""Driver for the Qwen3 decode megakernel (qwen3_mk.hip): one cooperative launch per generated token.

Builds the kernel with hipcc for the model's sizes (cached by source hash), lays out the same int8 weights as the
decode lab (fused QKV and gate-up, one float32 scale per row), and keeps the token, the position and the generated
tokens on the device, so steps are queued back to back without host synchronisation.
Use: python -m r9700_vllm.lab.megakernel MODEL_DIR [--tokens 256] [--blocks N ...] (on the card, in the vLLM image).
"""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from r9700_vllm.kernels import w8a16
from r9700_vllm.lab import qwen3_ref as ref

HIPCC = os.environ.get("HIPCC", "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/bin/hipcc")
SOURCE = Path(__file__).with_name("qwen3_mk.hip")
POINTERS = ("layers", "embed", "head", "head_s", "final_norm", "cos", "sin", "kc", "vc", "x", "qkv", "att", "gu",
            "logits", "best", "token", "pos", "out_tokens", "bar", "flags", "trace", "head_sign", "head_mag", "screen",
            "att_part", "att_cnt")


def permute_columns(q: torch.Tensor) -> torch.Tensor:
    """Reorder each row's columns for the megakernel: within every 512-column chunk, lane l's 16 bytes hold columns
    q * 128 + l * 4 + e in word q, byte e, so the lane's activations are four float4 contiguous across the wave."""
    n, k = q.shape
    return q.reshape(n, k // 512, 4, 32, 4).permute(0, 1, 3, 2, 4).reshape(n, k).contiguous()


def pack_sign_rows(q: torch.Tensor) -> torch.Tensor:
    """1-bit screen of an int8 output head: bit b of word l in row r is 1 when q[r, l * 32 + b] > 0, so lane l of a
    wave holds the signs of columns l * 32 .. l * 32 + 31."""
    n, k = q.shape
    bits = (q > 0).to(torch.int64).reshape(n, k // 32, 32)
    words = (bits << torch.arange(32, device=q.device)).sum(dim=2)
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)


def _popcount(x: torch.Tensor) -> torch.Tensor:
    return sum((x >> b) & 1 for b in range(32))


def screen_scores_reference(words: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """The kernel's screen score for every row, the way the kernel computes it: sum over columns of s * h, with
    s = +1 for a set sign bit and -1 otherwise, from the eight bit-planes of the int8 activation h (two's complement,
    bit 7 weighs -128) and population counts of (signs AND plane)."""
    n, nw = words.shape
    w = words.to(torch.int64) & 0xFFFFFFFF
    u = h.to(torch.int64).reshape(nw, 32) & 0xFF
    weights = torch.arange(32, dtype=torch.int64)
    planes = [(((u >> p) & 1) << weights).sum(dim=1) for p in range(8)]
    wh = sum((-128 if p == 7 else 1 << p) * _popcount(w & planes[p][None, :]).sum(dim=1) for p in range(8))
    return 2 * wh - h.to(torch.int64).sum()


class Params(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in POINTERS] + [
        ("max_len", ctypes.c_int32), ("step", ctypes.c_int32), ("eps", ctypes.c_float), ("scale", ctypes.c_float),
        ("margin", ctypes.c_float)]


def build(cfg: ref.Qwen3Config, extra: dict | None = None) -> ctypes.CDLL:
    defines = {"MK_H": cfg.hidden, "MK_QH": cfg.heads, "MK_KVH": cfg.kv_heads, "MK_HD": cfg.head_dim,
               "MK_I": cfg.intermediate, "MK_V": cfg.vocab, "MK_L": cfg.layers, **(extra or {})}
    flags = ["-O3", "--offload-arch=gfx1201", "-shared", "-fPIC"] + [f"-D{k}={v}" for k, v in sorted(defines.items())]
    key = hashlib.sha256((SOURCE.read_text() + " ".join(flags)).encode()).hexdigest()[:16]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "r9700-mk"
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / f"qwen3_mk_{key}.so"
    if not lib.exists():
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([HIPCC, *flags, "-o", str(tmp), str(SOURCE)], check=True)
        tmp.rename(lib)
    so = ctypes.CDLL(str(lib))
    so.mk_step.argtypes = [ctypes.POINTER(Params), ctypes.c_int, ctypes.c_void_p]
    so.mk_max_blocks.argtypes = [ctypes.POINTER(ctypes.c_int)]
    so.mk_wall_clock_khz.restype = ctypes.c_int
    assert so.mk_params_size() == ctypes.sizeof(Params), "Params layout differs between C and Python"
    return so


class Qwen3MK:
    def __init__(self, cfg: ref.Qwen3Config, w: dict, max_len: int = 2048, blocks: int | None = None,
                 extra_defines: dict | None = None):
        self.cfg, self.max_len = cfg, max_len
        self.lib = build(cfg, extra_defines)
        dev = w["model.embed_tokens.weight"].device
        bf16 = torch.bfloat16
        self.embed = w["model.embed_tokens.weight"].to(bf16).contiguous()
        head = w.get("lm_head.weight", w["model.embed_tokens.weight"])
        head_q, self.head_s = w8a16.quantize_per_channel(head)
        self.head_q = permute_columns(head_q)
        # 1-bit screen of the head (used when built with MK_SCREEN=1): sign words and mean |w| per row.
        self.head_sign = pack_sign_rows(head_q)
        self.head_mag = (head_q.abs().float().mean(dim=1) * self.head_s).contiguous()
        self.screen = torch.zeros(head_q.shape[0], dtype=torch.float32, device=head_q.device)
        self.att_part = torch.zeros(cfg.heads * 8 * (2 + cfg.head_dim), dtype=torch.float32, device=head_q.device)
        self.att_cnt = torch.zeros(cfg.heads, dtype=torch.int32, device=head_q.device)
        del head_q
        self.final_norm = w["model.norm.weight"].to(bf16).contiguous()
        self.keep = []  # tensors referenced only by raw pointers
        rows = []
        for i in range(cfg.layers):
            p = f"model.layers.{i}."
            qkv = torch.cat([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"], w[p + "self_attn.v_proj.weight"]])
            gu = torch.cat([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]])
            parts = []
            for mat in (qkv, w[p + "self_attn.o_proj.weight"], gu, w[p + "mlp.down_proj.weight"]):
                q, s = w8a16.quantize_per_channel(mat)
                parts += [permute_columns(q), s]
            parts += [w[p + n].to(bf16).contiguous() for n in ("input_layernorm.weight", "post_attention_layernorm.weight",
                                                                "self_attn.q_norm.weight", "self_attn.k_norm.weight")]
            parts = [t.contiguous() for t in parts]
            self.keep += parts
            rows.append([t.data_ptr() for t in parts])
        self.layer_table = torch.tensor(rows, dtype=torch.int64, device=dev)
        cos, sin = ref.rope_tables(cfg, max_len, dev)
        self.cos, self.sin = cos.contiguous(), sin.contiguous()
        hd, kvh, f32 = cfg.head_dim, cfg.kv_heads, torch.float32
        self.kc = torch.zeros((cfg.layers, kvh, max_len, hd), dtype=bf16, device=dev)
        self.vc = torch.zeros_like(self.kc)
        self.x = torch.zeros(cfg.hidden, dtype=f32, device=dev)
        self.qkv = torch.zeros((cfg.heads + 2 * kvh) * hd, dtype=f32, device=dev)
        self.att = torch.zeros(cfg.heads * hd, dtype=f32, device=dev)
        self.gu = torch.zeros(2 * cfg.intermediate, dtype=f32, device=dev)
        self.logits = torch.zeros(cfg.vocab, dtype=f32, device=dev)
        self.best = torch.zeros(4, dtype=torch.int64, device=dev)
        self.token = torch.zeros(1, dtype=torch.int64, device=dev)
        self.pos = torch.zeros(1, dtype=torch.int32, device=dev)
        self.out_tokens = torch.zeros(max_len, dtype=torch.int32, device=dev)
        self.bar = torch.zeros(8, dtype=torch.int32, device=dev)
        self.flags = torch.zeros(256, dtype=torch.int32, device=dev)
        self.trace = torch.zeros(1024, dtype=torch.int64, device=dev)
        ptr = {"layers": self.layer_table, "embed": self.embed, "head": self.head_q, "head_s": self.head_s,
               "final_norm": self.final_norm, "cos": self.cos, "sin": self.sin, "kc": self.kc, "vc": self.vc, "x": self.x,
               "qkv": self.qkv, "att": self.att, "gu": self.gu, "logits": None, "best": self.best, "token": self.token,
               "pos": self.pos, "out_tokens": self.out_tokens, "bar": self.bar, "flags": self.flags, "trace": None,
               "head_sign": self.head_sign, "head_mag": self.head_mag, "screen": self.screen,
               "att_part": self.att_part, "att_cnt": self.att_cnt}
        self.params = Params(**{k: (v.data_ptr() if v is not None else None) for k, v in ptr.items()},
                             max_len=max_len, step=0, eps=cfg.eps, scale=cfg.head_dim ** -0.5, margin=8.0)
        most = ctypes.c_int(0)
        assert self.lib.mk_max_blocks(ctypes.byref(most)) == 0
        self.max_blocks = most.value
        self.blocks = min(blocks or self.max_blocks, self.max_blocks)

    def step(self, index: int = 0, logits: bool = False) -> None:
        """One token: reads the token and position on the device, writes the next token and position + 1."""
        self.params.step = index
        self.params.logits = self.logits.data_ptr() if logits else None
        rc = self.lib.mk_step(ctypes.byref(self.params), self.blocks, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc != 0:
            raise RuntimeError(f"megakernel launch failed with HIP error {rc}")

    def prime(self, prompt: list[int]) -> None:
        """Feed the prompt one token at a time; the last prompt token is left for the first generated step."""
        self.pos.zero_()
        self.att_cnt.zero_()  # split-attention counters start from zero (an aborted step can leave them anywhere)
        for t in prompt[:-1]:
            self.token.fill_(t)
            self.step()
        self.token.fill_(prompt[-1])

    def run(self, n: int) -> list[int]:
        for i in range(n):
            self.step(i)
        torch.cuda.synchronize()
        self.check()
        return self.out_tokens[:n].tolist()

    def trace_step(self) -> dict:
        """One step with block 0's clock recorded at every barrier: average microseconds of work and of waiting per
        phase (qkv, attention, o, gate-up, down per layer; the output head once)."""
        self.params.trace = self.trace.data_ptr()
        self.trace.zero_()
        self.step()
        torch.cuda.synchronize()
        self.params.trace = None
        self.check()
        khz = self.lib.mk_wall_clock_khz()
        t = self.trace.tolist()
        us = lambda a, b: (t[b] - t[a]) * 1000.0 / khz
        names = ["qkv", "attention", "o", "gate_up", "down"]
        out = {n: {"work_us": 0.0, "wait_us": 0.0} for n in names + ["head"]}
        nbar = 5 * self.cfg.layers + 1
        for k in range(1, nbar + 1):
            name = "head" if k == nbar else names[(k - 1) % 5]
            prev_exit = 0 if k == 1 else 2 * (k - 1) + 1
            out[name]["work_us"] += us(prev_exit, 2 * k)
            out[name]["wait_us"] += us(2 * k, 2 * k + 1)
        total = us(0, 2 * nbar + 1)
        per_layer = {n: {k: round(v / self.cfg.layers, 2) for k, v in out[n].items()} for n in names}
        return {"step_us": round(total, 1), "per_layer_us": per_layer, "head_us": {k: round(v, 2) for k, v in out["head"].items()},
                "wait_total_us": round(sum(v["wait_us"] for v in out.values()), 1), "clock_khz": khz}

    def check(self) -> None:
        if int(self.bar[2].item()):
            arrived = int(self.bar[3].item())
            self.bar[:4].zero_()
            self.att_cnt.zero_()
            raise RuntimeError(f"a grid barrier timed out with {arrived} of {self.blocks} workgroups arrived")


def main():
    from r9700_vllm.lab.qwen3_lab import Qwen3Lab, load

    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--blocks", type=int, nargs="*", default=[])
    ap.add_argument("--variants", nargs="*", default=["pf1"], help="pf1 (prefetch at barriers) or pf0, optionally +NAME=VALUE defines")
    ap.add_argument("--tiles", help="decode-lab tiles from tune.py, for the comparison run")
    ap.add_argument("--margins", type=float, nargs="*", default=[2.0, 4.0, 8.0], help="screen margins in logits")
    ap.add_argument("--depths", type=int, nargs="*", default=[], help="also time decoding after this many context tokens")
    args = ap.parse_args()
    cfg, w = load(args.model_dir, "cuda")
    prompt = [151643, 785, 6722, 315, 9625, 374]
    # Reference logits at the prompt's last position, on dequantized int8 weights.
    deq = dict(w)
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            q, s = w8a16.quantize_per_channel(w[p + name + ".weight"])
            deq[p + name + ".weight"] = (q.float() * s[:, None]).to(w[p + name + ".weight"].dtype)
    q, s = w8a16.quantize_per_channel(w["model.embed_tokens.weight"])
    deq["lm_head.weight"] = (q.float() * s[:, None]).to(torch.bfloat16)
    ref_logits = ref.forward(cfg, deq, torch.tensor(prompt, device="cuda"))[-1]
    del deq
    # Greedy tokens of the Triton decode lab (same int8 weights) for agreement.
    tiles = None
    if args.tiles:
        tiles = {name: (t["bn"], t["bk"], t["nw"]) for name, t in json.load(open(args.tiles)).items()}
    lab = Qwen3Lab(cfg, w, tiles=tiles)
    lab.capture()
    lab.prime(prompt)
    lab_tokens = lab.run(args.tokens)
    del lab
    torch.cuda.empty_cache()
    depth_ref = {}
    for variant in args.variants:
        name, *rest = variant.split("+")
        defines = {"MK_PREFETCH": 1 if name == "pf1" else 0}
        defines.update(dict(kv.split("=") for kv in rest))
        mk = Qwen3MK(cfg, w, extra_defines=defines, max_len=max([2048] + [d + args.tokens + 16 for d in args.depths]))
        probe = {}
        for blocks in sorted({8, 16, 24, 32, 40, 48, 56, 64, mk.max_blocks}):
            if blocks > mk.max_blocks:
                continue
            mk.blocks = blocks
            mk.pos.zero_()
            mk.token.fill_(prompt[0])
            mk.step()
            torch.cuda.synchronize()
            try:
                mk.check()
                probe[blocks] = "ok"
            except RuntimeError as e:
                probe[blocks] = str(e)
        print(json.dumps({"variant": variant, "test": "residency", "max_blocks": mk.max_blocks, "probe": probe}), flush=True)
        mk.att_cnt.zero_()
        good = [b for b, r in probe.items() if r == "ok"]
        if not good:
            continue
        mk.blocks = max(good)
        mk.pos.zero_()
        mk.att_cnt.zero_()
        for t in prompt:
            mk.token.fill_(t)
            mk.step(logits=True)
        torch.cuda.synchronize()
        mk.check()
        diff = (mk.logits - ref_logits).abs().max().item()
        print(json.dumps({"variant": variant, "test": "correctness", "max_blocks": mk.max_blocks, "max_abs_logit_diff": round(diff, 4),
                          "logit_scale": round(ref_logits.abs().max().item(), 2),
                          "same_argmax": bool(mk.logits.argmax() == ref_logits.argmax()), "next_token": int(mk.token.item())}), flush=True)
        for blocks in (args.blocks or [max(good)]):
            mk.blocks = min(blocks, mk.max_blocks)
            mk.prime(prompt)
            mk.run(8)
            mk.prime(prompt)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            toks = mk.run(args.tokens)
            el = time.monotonic() - t0
            same = next((i for i, (a, b) in enumerate(zip(toks, lab_tokens)) if a != b), len(toks))
            print(json.dumps({"variant": variant, "test": "decode", "blocks": mk.blocks, "tokens": args.tokens, "seconds": round(el, 4),
                              "tok_s": round(args.tokens / el, 1), "same_prefix_as_lab": same,
                              "same_total": sum(a == b for a, b in zip(toks, lab_tokens)), "first_tokens": toks[:8]}), flush=True)
            print(json.dumps({"variant": variant, "test": "trace", "blocks": mk.blocks, **mk.trace_step()}), flush=True)
            if defines.get("MK_SCREEN") == "1":
                for margin in args.margins:
                    mk.params.margin = margin
                    mk.prime(prompt)
                    torch.cuda.synchronize()
                    mk.bar[5:7].zero_()
                    t0 = time.monotonic()
                    toks = mk.run(args.tokens)
                    el = time.monotonic() - t0
                    same = next((i for i, (a, b) in enumerate(zip(toks, lab_tokens)) if a != b), len(toks))
                    steps = args.tokens + len(prompt) - 1
                    print(json.dumps({"variant": variant, "test": "screen", "margin": margin, "tok_s": round(args.tokens / el, 1),
                                      "candidates_per_token": round(int(mk.bar[6].item()) / args.tokens, 1),
                                      "steps_differing_from_exact": int(mk.bar[5].item()), "same_prefix_as_lab": same,
                                      "same_total": sum(a == b for a, b in zip(toks, lab_tokens))}), flush=True)
                mk.params.margin = 8.0
        for depth in args.depths:
            # Synthetic context (fixed seed, ordinary token ids) fed step by step, then timed decoding at that depth.
            g = torch.Generator().manual_seed(depth)
            ctx = prompt + torch.randint(1000, 100000, (depth - len(prompt),), generator=g).tolist()
            mk.prime(ctx)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            toks = mk.run(args.tokens)
            el = time.monotonic() - t0
            ref_toks = depth_ref.setdefault(depth, toks)  # the first variant's tokens are the reference at this depth
            same = next((i for i, (a, b) in enumerate(zip(toks, ref_toks)) if a != b), len(toks))
            print(json.dumps({"variant": variant, "test": "depth", "context": depth, "tokens": args.tokens,
                              "tok_s": round(args.tokens / el, 1), "same_prefix_as_first_variant": same,
                              **{k: v for k, v in mk.trace_step().items() if k in ("step_us", "per_layer_us")}}), flush=True)
        del mk
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
