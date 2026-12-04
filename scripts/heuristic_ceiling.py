#!/usr/bin/env python
"""Ceiling measurement: what does a competent policy achieve on our transport fork?

Run it before concluding that a learning failure is an environment failure::

    python scripts/heuristic_ceiling.py

It compares three policies under several reward settings:

* **dribble** -- a discrete port of VMAS's own ``HeuristicPolicy``. The VMAS
  version uses hermite splines for continuous control, but its core idea is one
  line: aim at the point BEHIND the package, opposite the goal, then push
  through it. That ports exactly to our five actions.
* **naive** -- drive straight at the nearest package. This is what undirected
  exploration looks like.
* **still** -- do nothing.

The gap between them is the whole Sync A story: competent play scores hugely,
standing still scores zero, and *approaching a package without getting behind
it first* scores badly negative. An agent exploring randomly sees the third,
so the gradient points away from engaging at all. The VMAS paper calls this an
environment "requiring a high initial exploration".

"""
import torch
from dc.train.config import load_config, spec_from_config
from dc.envs.transport import TransportEnv

import argparse

_p = argparse.ArgumentParser(description=__doc__)
_p.add_argument("--env", default="configs/env/transport_n12.yaml")
_p.add_argument("--episodes", type=int, default=16)
_args = _p.parse_args()

cfg = load_config("configs/base.yaml", _args.env)
spec = spec_from_config(cfg)
N, M = spec.n_agents, spec.n_packages
PKG_R, AGENT_R = 0.15 / 2, 0.03
DIRS = torch.tensor([[0.,0.], [0.,1.], [0.,-1.], [-1.,0.], [1.,0.]])  # stay,up,down,left,right

def parse(state):
    e = state.shape[0]
    agent_pos = state[:, :2*N].reshape(e, N, 2)
    pkg_pos = state[:, 4*N:4*N + 2*M].reshape(e, M, 2)
    goal = state[:, -2:]
    return agent_pos, pkg_pos, goal

def to_discrete(move):
    """Pick the action whose direction best matches `move`."""
    n = move.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    scores = (move / n) @ DIRS.T                      # (E, N, 5)
    scores[..., 0] = 0.05                             # tiny bias so 'stay' wins only if no direction helps
    return scores.argmax(-1)

def dribble(data):
    agent_pos, pkg_pos, goal = parse(data["state"])
    d = (agent_pos[:, :, None, :] - pkg_pos[:, None, :, :]).norm(dim=-1)   # (E,N,M)
    nearest = d.argmin(-1)                                                  # (E,N)
    my_pkg = torch.gather(pkg_pos[:, None].expand(-1, N, -1, -1), 2,
                          nearest[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    to_goal = goal[:, None, :] - my_pkg
    direction = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    hit_pos = my_pkg - direction * (PKG_R + AGENT_R)      # stand behind the package
    to_hit = hit_pos - agent_pos
    in_position = to_hit.norm(dim=-1, keepdim=True) < 0.05
    move = torch.where(in_position, direction, to_hit)     # in position -> push toward goal
    return to_discrete(move)

def naive(data):
    off = data["agent_features"][..., 4:6]
    return to_discrete(off)

def still(data):
    return torch.zeros(ENVS, N, dtype=torch.long)

ENVS = _args.episodes
def run(pol, **over):
    phys = {**cfg["env"]["physics"], **over}
    env = TransportEnv(spec, num_envs=ENVS, device="cpu", seed=0, **phys)
    data, ret, contact = env.reset(), torch.zeros(ENVS), 0
    for _ in range(spec.episode_limit):
        data, r, d, info = env.step(pol(data))
        ret += r.squeeze(-1)
        contact += int((data["gt_coalitions"] > 0).sum())
    pkg = info["delivered_total"].float()
    return float(ret.mean()), float(pkg.mean()), float(pkg.max()), 100*contact/(ENVS*N*spec.episode_limit)

CONFIGS = {
    "stock-like (shap 100, coll 0, bonus 0)":  dict(shaping_factor=100.0, collision_penalty=0.0, delivery_bonus=0.0),
    "stock + our bonus (100/0/25)":            dict(shaping_factor=100.0, collision_penalty=0.0, delivery_bonus=25.0),
    "attempt 1 (10/0.01/5)":                   dict(shaping_factor=10.0, collision_penalty=0.01, delivery_bonus=5.0),
    "attempt 2 (1/0/25)":                      dict(shaping_factor=1.0, collision_penalty=0.0, delivery_bonus=25.0),
}

print(f"{_args.env}: {ENVS} episodes x {spec.episode_limit} steps, N={N}, M={M}\n")
print(f"{'reward config':<40} {'policy':<10} {'return':>9} {'pkgs/ep':>8} {'best':>5} {'contact%':>9}")
for cname, over in CONFIGS.items():
    for pname, pol in [("dribble", dribble), ("naive", naive), ("still", still)]:
        ret, pkg, best, con = run(pol, **over)
        print(f"{cname:<40} {pname:<10} {ret:>9.2f} {pkg:>8.2f} {best:>5.0f} {con:>8.1f}%")
    print()
