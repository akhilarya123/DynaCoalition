"""3.40: the explicit superadditive term in the slot head.

The 3.39 ladder found oracle ~= uniform_s: a PERFECT partition performed the
same as a constant one. Probing the trained mixer showed g is straight to
within 0.5% over the operating range, so a coalition's value is essentially
proportional to the sum of its members' Q -- which cannot express the
threshold the task is built on ("this package moves only once 3 agents push").
These tests cover the `quadratic` term added to restore that curvature.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from dc.contracts import EnvSpec
from dc.mixers.coalition_mix import CoalitionMix, MonotoneSlotNet

COND = 12


def _spec() -> EnvSpec:
    return EnvSpec(n_agents=6, n_packages=4, obs_dim=42, state_dim=42, x_dim=10,
                   n_actions=5, episode_limit=400, k_slots_override=5)


def test_the_flag_defaults_off_so_every_existing_run_is_unchanged():
    g = MonotoneSlotNet(COND)
    assert g.quadratic is False and g.hyper_c is None
    assert CoalitionMix(_spec()).g.hyper_c is None


def test_off_and_on_differ_only_by_the_new_term():
    torch.manual_seed(0)
    plain = MonotoneSlotNet(COND)
    curved = MonotoneSlotNet(COND, quadratic=True)
    curved.load_state_dict(plain.state_dict(), strict=False)
    q = torch.rand(7, 1) * 5
    phi = torch.randn(7, COND)
    extra = F.softplus(curved.hyper_c(phi)) * F.relu(q).pow(2)
    assert torch.allclose(curved(q, phi), plain(q, phi) + extra, atol=1e-6)


def test_it_stays_monotone_in_q_which_is_what_IGM_rests_on():
    torch.manual_seed(1)
    g = MonotoneSlotNet(COND, quadratic=True)
    phi = torch.randn(64, COND)
    q = torch.linspace(-4.0, 20.0, 64).unsqueeze(-1).requires_grad_(True)
    g(q, phi).sum().backward()
    assert (q.grad >= -1e-6).all(), f"dg/dq went negative: min {q.grad.min()}"


def test_the_term_is_inert_for_negative_q_so_it_cannot_break_monotonicity():
    torch.manual_seed(2)
    g = MonotoneSlotNet(COND, quadratic=True)
    phi = torch.randn(5, COND)
    q = -torch.rand(5, 1) - 0.5
    plain_part = (F.elu(q * torch.abs(g.hyper_w1(phi)) + g.hyper_b1(phi))
                  * torch.abs(g.hyper_w2(phi))).sum(-1, keepdim=True)
    assert torch.allclose(g(q, phi), plain_part, atol=1e-6)


def test_it_actually_curves_unlike_the_trained_plain_head():
    """The plain head CAN curve but learns not to (0.19-0.52% in 3.39 runs).
    With the term on, curvature is present by construction."""
    torch.manual_seed(3)
    g = MonotoneSlotNet(COND, quadratic=True)
    phi = torch.randn(1, COND).expand(32, COND)
    q = torch.linspace(0.0, 16.0, 32).unsqueeze(-1)
    y = g(q, phi).squeeze(-1)
    xs = q.squeeze(-1)
    fit = torch.linalg.lstsq(torch.stack([xs, torch.ones_like(xs)], -1),
                             y.unsqueeze(-1)).solution.squeeze(-1)
    resid = (y - (fit[0] * xs + fit[1])).abs().max()
    assert resid / (y.max() - y.min()) > 0.01, "quadratic term produced a straight line"


def test_curvature_makes_Q_tot_care_MORE_about_who_is_with_whom():
    """The point of the change. Same Q values, same coalition SIZES, members
    swapped: a superadditive mixer must react more than a linear one."""
    torch.manual_seed(4)
    spec = _spec()
    B, T, N, K = 2, 6, spec.n_agents, spec.k_slots
    q_sel = torch.rand(B, T, N) * 4
    h = torch.randn(B, T, N, 64); x = torch.randn(B, T, N, spec.x_dim)
    s = torch.randn(B, T, spec.state_dim)
    labels = torch.tensor([1, 1, 1, 2, 2, 0]).view(1, 1, N).expand(B, T, N)
    S = F.one_hot(labels, K + 1).float()
    S_swapped = S[:, :, torch.tensor([3, 1, 2, 0, 4, 5]), :]   # sizes kept, members swapped

    def sensitivity(quad: bool) -> float:
        torch.manual_seed(7)
        mx = CoalitionMix(spec, quadratic=quad)
        with torch.no_grad():
            a = mx._q_tot_for(S, q_sel, h, x, s)
            b = mx._q_tot_for(S_swapped, q_sel, h, x, s)
            return ((a - b).abs().mean() / (a.std() + 1e-8)).item()

    assert sensitivity(True) > sensitivity(False), (
        f"curved {sensitivity(True):.4f} not more partition-sensitive "
        f"than linear {sensitivity(False):.4f}")
