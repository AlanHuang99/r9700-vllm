"""Processor checks of the screened output head for vLLM (kernels/head_screen.py): 1-bit screen scores equal the
sign arithmetic, and the screened logits keep the exact int8 scores of the best screen candidates and -inf
elsewhere, so a greedy step picks the same token as the full int8 head whenever that token is a candidate."""
import torch

from r9700_vllm.kernels import head_screen, w8a16


def test_screen_scores_equal_sign_arithmetic():
    torch.manual_seed(0)
    v, h, m = 300, 256, 3
    q = torch.randint(-127, 128, (v, h), dtype=torch.int8)
    signs = head_screen.pack_signs(q)
    mag = torch.rand(v)
    x = torch.randn(m, h)
    got = head_screen.screen_scores(signs, mag, x)
    xq, hs = head_screen.quantize_activation(x)
    sgn = torch.where(q > 0, 1.0, -1.0).double()
    want = (xq.double() @ sgn.T) * mag.double()[None, :] * hs.double()[:, None]
    assert got.shape == (m, v)
    assert torch.allclose(got.double(), want, rtol=1e-5, atol=1e-4)


def test_screened_logits_keep_exact_top_candidates():
    torch.manual_seed(1)
    v, h, m = 2000, 256, 2
    w = torch.randn(v, h)
    q, s = w8a16.quantize_per_channel(w)
    signs = head_screen.pack_signs(q)
    mag = (q.abs().float().mean(dim=1) * s).contiguous()
    x = torch.randn(m, h)
    exact = (x.double() @ (q.double() * s.double()[:, None]).T)
    logits = head_screen.screened_logits(x, q, s, signs, mag, candidates=400)
    assert logits.shape == (m, v)
    for r in range(m):
        finite = torch.isfinite(logits[r])
        assert int(finite.sum()) == 400
        assert torch.allclose(logits[r][finite].double(), exact[r][finite], rtol=1e-4, atol=1e-3)
        assert int(logits[r].argmax()) == int(exact[r].argmax())


def test_screened_logits_from_float_weights_and_chunked_signs():
    torch.manual_seed(2)
    v, h, m = 1500, 256, 3
    w = torch.randn(v, h)
    signs = head_screen.pack_signs(w, rows_per_chunk=97)
    assert torch.equal(signs, head_screen.pack_signs(w))
    mag = head_screen.row_magnitudes(w, rows_per_chunk=97)
    assert torch.allclose(mag, w.abs().mean(dim=1))
    x = torch.randn(m, h)
    exact = x.double() @ w.double().T
    logits = head_screen.screened_logits(x, w, None, signs, mag, candidates=300)
    for r in range(m):
        finite = torch.isfinite(logits[r])
        assert int(finite.sum()) == 300
        assert torch.allclose(logits[r][finite].double(), exact[r][finite], rtol=1e-4, atol=1e-3)
        assert int(logits[r].argmax()) == int(exact[r].argmax())
