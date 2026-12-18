"""Processor checks of the HIP int4 kernel's activation preparation (kernels/w4_hip.py): activations as 16-bit integers
with one scale per row and group of 32 columns, split into a signed high byte and an unsigned low byte, packed in the
byte order that matches vLLM's ExLlama nibble order, plus per-group sums; the integer arithmetic the kernel does on
them reproduces the exact per-group dot products."""
import torch

from r9700_vllm.kernels import w4_hip, w4a16


def test_prep_reproduces_group_dot_products_exactly():
    torch.manual_seed(0)
    m, n, k, group = 3, 5, 256, 32
    values = torch.randint(0, 16, (n, k), dtype=torch.int32)
    words = w4a16.pack_skinny(values)
    x = torch.randn(m, k)
    hi, lo, gsum, xs = w4_hip.prepare_activations(x, group)
    assert hi.shape == (m, k // 4) and lo.shape == (m, k // 4) and gsum.shape == (m, k // group) and xs.shape == (m, k // group)
    xq = torch.round(x.reshape(m, -1, group) / xs[:, :, None]).clamp(-32767, 32767).to(torch.int64).reshape(m, k)
    got = w4_hip.reference_from_prepared(words, hi, lo, gsum, group)
    want = torch.stack([xq[:, g * group:(g + 1) * group] @ (values[:, g * group:(g + 1) * group].to(torch.int64) - 8).T
                        for g in range(k // group)], dim=2)
    assert got.shape == (m, n, k // group)
    assert torch.equal(got, want)


def test_prep_scales_recover_activations():
    torch.manual_seed(1)
    x = torch.randn(2, 128) * torch.tensor([[0.01], [50.0]])
    _, _, _, xs = w4_hip.prepare_activations(x, 32)
    assert (xs > 0).all()
    assert torch.allclose(xs, x.reshape(2, -1, 32).abs().amax(dim=2) / 32767)
