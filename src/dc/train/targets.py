"""The Double-Q TD target.

Plain Q-learning picks *and* evaluates the next action with the same network,
which systematically overestimates values: the max of noisy estimates is biased
upward. Double Q splits the two roles -- the **online** network chooses the
next action, the **target** network says what it is worth (van Hasselt et al.,
2016). Architecture.md Section 7 is the reference implementation; this is it,
in multi-agent recurrent form.

**No ``(1 - done)`` factor.** The 200-step limit is a truncation, not a
terminal state: packages respawn, so the task never really ends. Zeroing the
future value there would train the network to believe the world stops at step
200, for a clock the agent cannot observe. We bootstrap through it instead
(Pardo et al., 2018). ``terminated`` is kept as an argument for the day a task
with real terminal states shows up; in VMAS transport it is always None.
"""

from __future__ import annotations

from typing import Any

import torch

from dc.contracts import ContractError

__all__ = ["greedy_next_actions", "double_q_target"]


def _mask_unavailable(q: torch.Tensor, avail: torch.Tensor | None) -> torch.Tensor:
    if avail is None:
        return q
    return q.masked_fill(avail <= 0, float("-inf"))


def greedy_next_actions(q_online_next: torch.Tensor, avail_next: torch.Tensor | None) -> torch.Tensor:
    """The ONLINE network chooses: argmax over available actions. ``(B, T, N, 1)``."""
    return _mask_unavailable(q_online_next, avail_next).argmax(dim=-1, keepdim=True)


def double_q_target(
    *,
    q_online: torch.Tensor,
    q_target: torch.Tensor,
    target_mixer: Any,
    batch: dict[str, torch.Tensor],
    h_target: torch.Tensor,
    gamma: float,
    temperature: float = 1.0,
    terminated: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build ``y`` of shape ``(B, T, 1)``; no gradient flows through it.

    ``q_online`` and ``q_target`` are both ``(B, T+1, N, A)``, unrolled from
    t = 0 with their own hidden states. Everything here uses the *next* step,
    index ``1:``.
    """
    if q_online.shape != q_target.shape:
        raise ContractError(
            f"q_online {tuple(q_online.shape)} and q_target {tuple(q_target.shape)} must match"
        )

    with torch.no_grad():
        avail_next = batch.get("avail_actions")
        avail_next = None if avail_next is None else avail_next[:, 1:]

        a_star = greedy_next_actions(q_online[:, 1:], avail_next)          # online chooses
        q_next = q_target[:, 1:].gather(-1, a_star).squeeze(-1)            # target evaluates

        q_tot_next, _, _ = target_mixer(
            q_next,
            h_target[:, 1:],
            batch["agent_features"][:, 1:],
            batch["state"][:, 1:],
            batch["positions"][:, 1:],
            gt=batch["gt_coalitions"][:, 1:],
            mask=batch["mask"],
            detach=False,      # the target never trains anything; detaching it would be a no-op
            temperature=temperature,
        )

        y = batch["rewards"] + gamma * q_tot_next
        if terminated is not None:  # real terminal states, if a future task has them
            y = batch["rewards"] + gamma * (1.0 - terminated) * q_tot_next
    return y
