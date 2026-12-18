"""Processor checks of the megakernel's 1-bit output-head screen: the sign-bit layout the kernel reads and the score
it computes from bit-planes of an int8 activation equal the plain arithmetic."""
import torch

from r9700_vllm.lab.megakernel import pack_sign_rows, screen_scores_reference


def test_pack_sign_rows_layout():
    q = torch.randint(-127, 128, (3, 1024), dtype=torch.int8)
    words = pack_sign_rows(q)
    assert words.shape == (3, 32) and words.dtype == torch.int32
    for r in range(3):
        for lane in (0, 5, 31):
            w = int(words[r, lane]) & 0xFFFFFFFF
            for b in (0, 7, 31):
                assert ((w >> b) & 1) == int(q[r, lane * 32 + b] > 0)


def test_bitplane_screen_equals_sign_dot():
    torch.manual_seed(0)
    q = torch.randint(-127, 128, (50, 1024), dtype=torch.int8)
    h = torch.randint(-127, 128, (1024,), dtype=torch.int32)
    words = pack_sign_rows(q)
    got = screen_scores_reference(words, h)
    signs = torch.where(q > 0, 1, -1).to(torch.int64)
    assert torch.equal(got, signs @ h.to(torch.int64))
