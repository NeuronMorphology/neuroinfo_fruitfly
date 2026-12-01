"""CUDA is visible and computes correctly: checks the container's --nv passthrough on a GPU node.

Skipped automatically without torch or a CUDA device (tests/conftest.py).
"""
import pytest

pytestmark = pytest.mark.gpu


def test_cuda_matmul_matches_cpu():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    a = torch.randn(256, 256, generator=g)
    b = torch.randn(256, 256, generator=g)
    out = (a.cuda() @ b.cuda()).cpu()
    torch.testing.assert_close(out, a @ b, rtol=1e-3, atol=1e-3)
