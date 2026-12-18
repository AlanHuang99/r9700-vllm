"""Processor checks of the matrix-unit 4-bit kernel's arithmetic (kernels/w4_wmma.py): the ExLlama codes, the bfloat16
128 + c registers built with one AND-OR per pair, and the per-group product with the activation-sum correction."""
import struct
from pathlib import Path
from types import SimpleNamespace

import torch

from r9700_vllm.kernels import w4_wmma
from r9700_vllm.kernels.w4a16 import pack_skinny


def test_codes_undo_the_exllama_order():
    g = torch.Generator().manual_seed(5)
    c = torch.randint(0, 16, (24, 64), dtype=torch.int32, generator=g)
    assert torch.equal(w4_wmma.codes(pack_skinny(c)), c.to(torch.int64))


def test_registers_hold_bfloat16_128_plus_code_in_natural_order():
    g = torch.Generator().manual_seed(6)
    c = torch.randint(0, 16, (1, 8), dtype=torch.int32, generator=g)
    word = int(pack_skinny(c)[0, 0]) & 0xFFFFFFFF
    halves = []
    for reg in w4_wmma.bf16_pairs(word):
        halves += [reg & 0xFFFF, reg >> 16]
    values = [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in halves]
    assert values == [128.0 + v for v in c[0].tolist()]


def test_group_products_with_the_sum_correction_match_the_dequantized_product():
    g = torch.Generator().manual_seed(7)
    n, k = 32, 256
    c = torch.randint(0, 16, (n, k), dtype=torch.int32, generator=g)
    scales = (torch.rand(n, k // 32, generator=g) * 0.02 + 0.001).to(torch.bfloat16)
    x = (torch.randn(5, k, generator=g) * 3).to(torch.bfloat16)
    y = w4_wmma.reference(x, pack_skinny(c), scales)
    w = (c.double() - 8).reshape(n, k // 32, 32) * scales.double()[:, :, None]
    ref = x.double() @ w.reshape(n, k).T
    assert torch.allclose(y, ref, rtol=1e-9, atol=1e-9)


def test_supported_shapes():
    for k in (5376, 8192, 16384, 21504):                                     # Gemma 4 31B's input widths
        assert w4_wmma.supports(5, 5376, k, 32)
    assert not w4_wmma.supports(65, 5376, 5376, 32)
    assert not w4_wmma.supports(5, 5376, 5376, 64)
    assert not w4_wmma.supports(5, 5370, 5376, 32)
    assert not w4_wmma.supports(5, 5376, 5376 + 32, 32)                      # the block kernel reads 256 values per step


def test_build_switches_from_the_environment_reach_the_compiler_and_the_cache_key(tmp_path, monkeypatch):
    # R9700_W4_WMMA_DEFINES lets an engine run compare kernel variants; each variant gets its own cached library.
    calls = []

    def fake_run(cmd, check):
        calls.append(cmd)
        Path(cmd[cmd.index("-o") + 1]).write_text("")

    monkeypatch.setattr(w4_wmma.subprocess, "run", fake_run)
    monkeypatch.setattr(w4_wmma.ctypes, "CDLL", lambda path: SimpleNamespace(**{e: SimpleNamespace() for e in w4_wmma.ENTRIES}))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    names = []
    for defines in ("", "-DR9700_W2_NO_XFIRST"):
        monkeypatch.setenv("R9700_W4_WMMA_DEFINES", defines)
        monkeypatch.setattr(w4_wmma, "_LIB", None)
        w4_wmma.library()
        names.append(Path(calls[-1][calls[-1].index("-o") + 1]).name)
    assert "-DR9700_W2_NO_XFIRST" in calls[-1] and "-DR9700_W2_NO_XFIRST" not in calls[0]
    assert names[0] != names[1]
