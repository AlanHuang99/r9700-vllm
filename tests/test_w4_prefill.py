"""Routing of prompt products to the tuned tiles of vLLM's Triton W4A16 kernel (w4_dispatch.prefill): only with the
switch, only from the minimum row count, only for groups of 32 (the tiles were measured for Gemma 4 31B's groups)."""
from r9700_vllm import w4_dispatch


def test_prefill_tiles_only_with_the_switch_from_the_minimum_rows_and_for_groups_of_32(monkeypatch):
    monkeypatch.setattr(w4_dispatch, "_PREFILL", False)
    assert not w4_dispatch.prefill(2048, 32)
    monkeypatch.setattr(w4_dispatch, "_PREFILL", True)
    monkeypatch.setattr(w4_dispatch, "_PREFILL_MIN_ROWS", 1024)
    assert w4_dispatch.prefill(2048, 32) and w4_dispatch.prefill(1024, 32)
    assert not w4_dispatch.prefill(1023, 32)
    assert not w4_dispatch.prefill(2048, 128)


def test_prefill_tiles_are_the_measured_ones():
    assert w4_dispatch.PREFILL_TILES == {"BLOCK_M": 256, "BLOCK_N": 128, "num_warps": 8, "num_stages": 3}
