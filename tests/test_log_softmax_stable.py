"""Numerical accuracy and masking tests for log_softmax_stable (log1p tail-sum formulation).

Run: python tests/test_log_softmax_stable.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from laya.calibrate import fit_one_temperature
from laya.common import log_softmax_stable
from laya.train import rlcd_loss, soft_ce_loss


def test_high_confidence_float32_precision():
    # Gap of 18: exp(-18) ~= 1.523e-8 < float32 eps (1.19e-7).
    # Standard torch.log_softmax rounds log(1 + 1.523e-8) -> 0.0 (100% relative error).
    z32 = torch.tensor([[0.0, -18.0]], dtype=torch.float32, requires_grad=True)
    z64 = z32.detach().double()
    ref = torch.log_softmax(z64, dim=-1).double()

    old = torch.log_softmax(z32.detach(), dim=-1)
    new = log_softmax_stable(z32, dim=-1)

    old_err = abs(float(old[0, 0]) - float(ref[0, 0])) / abs(float(ref[0, 0]))
    new_err = abs(float(new.detach()[0, 0]) - float(ref[0, 0])) / abs(float(ref[0, 0]))
    assert old_err > 0.99, f"expected standard float32 log_softmax cancellation, got {old_err}"
    assert new_err < 1e-5, f"log_softmax_stable error too large: {new_err}"

    # Verify exact non-zero gradient on the winning logit
    loss = -new[0, 0]
    loss.backward()
    expected_grad = -math.exp(-18.0) / (1.0 + math.exp(-18.0))
    grad_err = abs(float(z32.grad[0, 0]) - expected_grad) / abs(expected_grad)
    assert grad_err < 1e-5, f"gradient error too large: {grad_err}"


def test_masked_extreme_negative_logits():
    # Logits below -1e4 used to lose to the old _MASKED = -1e4 sentinel.
    logits = torch.tensor([[-5e4, -5e4 - 1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    mask = torch.tensor([[True, True, False]], dtype=torch.bool)
    target = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

    loss = soft_ce_loss(logits, target, mask)
    expected = math.log1p(math.exp(-1.0))
    assert math.isfinite(float(loss))
    assert abs(float(loss) - expected) < 1e-5, f"got {float(loss)}, expected {expected}"

    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad[0, 2]) == 0.0


def test_ties_singleton_and_all_masked():
    # Tied peak
    z_tie = torch.tensor([[2.0, 2.0, -10.0]], dtype=torch.float32)
    lp_tie = log_softmax_stable(z_tie, dim=-1)
    ref_tie = torch.log_softmax(z_tie.double(), dim=-1).float()
    assert torch.allclose(lp_tie, ref_tie, atol=1e-6)

    # Singleton option
    z_one = torch.tensor([[3.5, 9.0]], dtype=torch.float32)
    m_one = torch.tensor([[True, False]], dtype=torch.bool)
    lp_one = log_softmax_stable(z_one, mask=m_one, dim=-1)
    assert float(lp_one[0, 0]) == 0.0
    assert lp_one[0, 1] == -torch.inf

    # All-masked row stays -inf, never NaN, and produces finite zero gradients in soft_ce_loss
    z_none = torch.tensor([[3.5, 9.0]], dtype=torch.float32, requires_grad=True)
    m_none = torch.tensor([[False, False]], dtype=torch.bool)
    lp_none = log_softmax_stable(z_none, mask=m_none, dim=-1)
    assert not torch.isnan(lp_none).any()
    loss_none = soft_ce_loss(z_none, torch.tensor([[0.0, 0.0]]), m_none)
    assert float(loss_none.detach()) == 0.0
    loss_none.backward()
    assert torch.isfinite(z_none.grad).all() and (z_none.grad == 0.0).all()

    # bfloat16 / float16 stability
    for dt in (torch.float16, torch.bfloat16):
        z_low = torch.tensor([[1.0, -3.0, 0.5]], dtype=dt, requires_grad=True)
        lp_low = log_softmax_stable(z_low, dim=-1)
        assert torch.isfinite(lp_low).all()
        (-lp_low[0, 0]).backward()
        assert torch.isfinite(z_low.grad).all()


def test_rlcd_and_temperature_fit_finite():
    torch.manual_seed(0)
    logits = torch.tensor([[-2e4, -2e4 + 0.5, 99.0], [1.0, -1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([[0.2, 0.8, 0.0], [0.7, 0.2, 0.1]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    qtype = torch.tensor([0, 0], dtype=torch.long)

    loss = rlcd_loss(logits, target, mask, qtype, sigma=0.2, samples=4)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()

    pairs = [(torch.tensor([12.0, -12.0]), torch.tensor([1.0, 0.0])) for _ in range(15)]
    t_fit = fit_one_temperature(pairs, min_n=10)
    assert math.isfinite(t_fit) and 0.5 <= t_fit <= 5.0


if __name__ == "__main__":
    test_high_confidence_float32_precision()
    test_masked_extreme_negative_logits()
    test_ties_singleton_and_all_masked()
    test_rlcd_and_temperature_fit_finite()
    print("PASS: test_log_softmax_stable")
