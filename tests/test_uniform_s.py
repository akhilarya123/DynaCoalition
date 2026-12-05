import numpy as np
import pytest
import torch

from dc.membership.uniform_s import UniformProvider


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_rows_are_uniform_and_sum_to_one(backend):
    b, t, n, k = 2, 3, 6, 3
    p = (np.zeros((b, t, n, 2), dtype="float32") if backend == "numpy"
         else torch.zeros(b, t, n, 2))
    S = UniformProvider().forward(p=p, k_slots=k)
    assert tuple(S.shape) == (b, t, n, k + 1)
    arr = S if backend == "numpy" else S.numpy()
    assert np.allclose(arr, 1.0 / (k + 1))
    assert np.allclose(arr.sum(-1), 1.0)


def test_is_deterministic_and_noiseless():
    """The whole point: unlike random_s, two calls agree exactly."""
    p = torch.zeros(2, 4, 6, 2)
    a = UniformProvider().forward(p=p, k_slots=3)
    b = UniformProvider().forward(p=p, k_slots=3)
    assert torch.equal(a, b)
    assert a.std(dim=-1).max().item() == pytest.approx(0.0)


def test_carries_no_gradient():
    """Parameter-free control: nothing downstream may train S."""
    p = torch.zeros(1, 2, 4, 2, requires_grad=True)
    S = UniformProvider().forward(p=p, k_slots=2)
    assert not S.requires_grad


def test_spreads_more_than_any_hard_assignment():
    """max membership is 1/(K+1), the floor -- maximal spreading by construction."""
    S = UniformProvider().forward(p=torch.zeros(1, 1, 5, 2), k_slots=4)
    assert S.max().item() == pytest.approx(1.0 / 5)
