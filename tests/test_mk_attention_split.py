"""Processor model of the persistent kernel's attention schedule: positions in chunks of 32, chunks dealt to the waves
of every split of a head, an online softmax per wave, a combine per block and a combine across splits that skips
blocks without positions. The result must equal plain softmax attention for every context length, including lengths
that leave some waves and some splits without positions (the case that produced NaN on the card)."""
import math

import pytest
import torch

WAVES = 8


def schedule(q, k, v, nsplit):
    n = k.shape[0]
    parts = []
    for split in range(nsplit):
        waves = []
        for wv in range(WAVES):
            m, l, acc = -math.inf, 0.0, torch.zeros_like(q)
            c = split * WAVES + wv
            while c * 32 < n:
                t = torch.arange(c * 32, min(c * 32 + 32, n))
                s = k[t] @ q
                m_new = max(m, float(s.max()))
                p = torch.exp(s - m_new)
                alpha = math.exp(m - m_new) if m != -math.inf else 0.0
                l = l * alpha + float(p.sum())
                acc = acc * alpha + p @ v[t]
                m = m_new
                c += nsplit * WAVES
            waves.append((m, l, acc))
        M = max(w[0] for w in waves)
        tot, o = 0.0, torch.zeros_like(q)
        for m, l, acc in waves:
            f = 0.0 if m == -math.inf else math.exp(m - M)
            tot += f * l
            o += f * acc
        parts.append((M, tot, o))
    M = max(p[0] for p in parts)
    tot, o = 0.0, torch.zeros_like(q)
    for m, l, acc in parts:
        if m == -math.inf:
            continue
        f = math.exp(m - M)
        tot += f * l
        o += f * acc
    return o / tot


@pytest.mark.parametrize("n", [1, 6, 31, 33, 200, 1000, 4097])
@pytest.mark.parametrize("nsplit", [1, 4])
def test_schedule_equals_softmax_attention(n, nsplit):
    torch.manual_seed(n)
    q = torch.randn(128, dtype=torch.float64) / 11.3
    k = torch.randn(n, 128, dtype=torch.float64)
    v = torch.randn(n, 128, dtype=torch.float64)
    want = torch.softmax(k @ q, dim=0) @ v
    got = schedule(q, k, v, nsplit)
    assert torch.isfinite(got).all()
    assert torch.allclose(got, want, rtol=1e-9, atol=1e-12)
