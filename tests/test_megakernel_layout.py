"""Processor check of the megakernel's weight layout: within each 512-column chunk, lane l's 16 bytes hold columns
q * 128 + l * 4 + e in word q, byte e (the order qwen3_mk.hip reads)."""
import torch

from r9700_vllm.lab.megakernel import permute_columns


def test_permute_columns_matches_kernel_order():
    n, k = 3, 1024
    logical = torch.arange(n * k, dtype=torch.int64).reshape(n, k) % 251 - 125
    stored = permute_columns(logical.to(torch.int8))
    for j in range(k // 512):
        for lane in (0, 1, 17, 31):
            for q in range(4):
                for e in range(4):
                    assert stored[1, j * 512 + lane * 16 + q * 4 + e] == logical[1, j * 512 + q * 128 + lane * 4 + e]


def test_permute_columns_keeps_rows_and_values():
    w = torch.randint(-127, 128, (5, 1536), dtype=torch.int8)
    p = permute_columns(w)
    assert p.shape == w.shape and p.dtype == torch.int8 and p.is_contiguous()
    assert torch.equal(p.sort(dim=1).values, w.sort(dim=1).values)
