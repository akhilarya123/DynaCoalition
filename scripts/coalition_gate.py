#!/usr/bin/env python
"""THE GATE: is there a physics setting where partitioning beats swarming?

Our N=6 ablation ladder found that *which* coalition you form does not matter
(decisions/abhishek.md 3.14). Section 3.15 explains why: friction is a fixed
subtraction, so near the pushing threshold every extra agent is superlinearly
valuable and "swarm one package, then the next" strictly beats splitting into
crews. The environment rewards NOT forming coalitions.

A cap on package speed should invert that: once a crew is big enough to reach
v_max, extra agents add nothing, so M crews moving M packages in parallel beat
one crew moving them serially.

This script tests that with SCRIPTED policies only -- no learning, minutes not
hours. It is a gate: if no setting makes `partition` clearly beat `swarm`, the
idea is dead and we stop before spending a night of GPU on it.

    python scripts/coalition_gate.py --episodes 32

Policies (all use the same dribble primitive -- stand behind the package,
opposite the goal, then push through it -- they differ ONLY in which package
each agent is sent to):

* **partition** -- agents split into M balanced crews, one package each,
  all crews working simultaneously. This is what a perfect coalition policy does.
* **swarm**     -- every agent pushes the SAME package, the one closest to the
  goal, then moves on to the next. This is the best non-coalition strategy.
* **dribble**   -- each agent independently goes to its own nearest package
  (the existing heuristic ceiling; an uncoordinated middle ground).
"""
import argparse
import torch

from dc.train.config import load_config, spec_from_config
from dc.envs.transport import TransportEnv

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--env", default="configs/env/transport_fast_shaped.yaml")
p.add_argument("--episodes", type=int, default=32)
p.add_argument("--masses", type=float, nargs="+", default=[3.0, 5.0])
p.add_argument("--steps", type=int, default=None,
               help="override episode_limit; parallelism needs an episode longer than one delivery cycle")
p.add_argument("--packages", type=int, default=None,
               help="override M; state_dim and k_slots follow (K must exceed M)")
p.add_argument("--speeds", type=str, nargs="+", default=["none", "0.5", "0.35", "0.25", "0.15"])
args = p.parse_args()

cfg = load_config("configs/base.yaml", args.env)
spec = spec_from_config(cfg)
import dataclasses
if args.packages:
    spec = dataclasses.replace(spec, n_packages=args.packages,
                               state_dim=4 * spec.n_agents + 4 * args.packages + 2,
                               k_slots_override=args.packages + 1)
if args.steps:
    spec = dataclasses.replace(spec, episode_limit=args.steps)
N, M, T = spec.n_agents, spec.n_packages, spec.episode_limit
PHYS = cfg["env"]["physics"]
NEED = int((PHYS["package_friction"] * PHYS["package_mass"]) // PHYS["agent_u_multiplier"]) + 1
N_CREWS = max(1, N // NEED)
PKG_R, AGENT_R = 0.15 / 2, 0.03
DIRS = torch.tensor([[0., 0.], [0., 1.], [0., -1.], [-1., 0.], [1., 0.]])
E = args.episodes


def parse(state):
    e = state.shape[0]
    agent_pos = state[:, :2 * N].reshape(e, N, 2)
    pkg_pos = state[:, 4 * N:4 * N + 2 * M].reshape(e, M, 2)
    pkg_vel = state[:, 4 * N + 2 * M:4 * N + 4 * M].reshape(e, M, 2)
    goal = state[:, -2:]
    return agent_pos, pkg_pos, pkg_vel, goal


def to_discrete(move):
    n = move.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    scores = (move / n) @ DIRS.T
    scores[..., 0] = 0.05
    return scores.argmax(-1)


def push(agent_pos, target_pkg, goal):
    """The dribble primitive: get behind `target_pkg`, then push it at the goal."""
    to_goal = goal[:, None, :] - target_pkg
    direction = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    hit_pos = target_pkg - direction * (PKG_R + AGENT_R)
    to_hit = hit_pos - agent_pos
    in_position = to_hit.norm(dim=-1, keepdim=True) < 0.05
    return to_discrete(torch.where(in_position, direction, to_hit))


def gather_pkg(pkg_pos, idx):
    """idx (E,N) -> that agent's assigned package position (E,N,2)."""
    return torch.gather(pkg_pos[:, None].expand(-1, N, -1, -1), 2,
                        idx[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)


def partition(data):
    """Form exactly N//NEED crews of NEED agents, each on a *different* package.

    Crews go to the N_CREWS packages closest to the goal and ignore the rest.
    This is what a perfect coalition policy does: agree who works on what, and
    agree to LEAVE the surplus packages alone rather than spread too thin.
    """
    agent_pos, pkg_pos, _, goal = parse(data["state"])
    pkg_to_goal = (pkg_pos - goal[:, None, :]).norm(dim=-1)              # (E,M)
    chosen = pkg_to_goal.argsort(dim=1)[:, :N_CREWS]                     # (E,C)
    chosen_pos = torch.gather(pkg_pos, 1, chosen[..., None].expand(-1, -1, 2))
    d = (agent_pos[:, :, None, :] - chosen_pos[:, None, :, :]).norm(dim=-1)  # (E,N,C)

    # greedy balanced fill: cheapest (agent, crew) first, each crew caps at NEED
    idx = torch.zeros(E, N, dtype=torch.long)
    cost = d.clone()
    filled = torch.zeros(E, N_CREWS, dtype=torch.long)
    taken = torch.zeros(E, N, dtype=torch.bool)
    for _ in range(N):
        flat = cost.view(E, -1).argmin(dim=1)
        a, c = flat // N_CREWS, flat % N_CREWS
        rows = torch.arange(E)
        idx[rows, a] = chosen[rows, c]
        taken[rows, a] = True
        filled[rows, c] += 1
        cost[rows, a, :] = float("inf")                       # agent is spoken for
        full = filled[rows, c] >= NEED
        cost[rows[full], :, c[full]] = float("inf")           # crew is full
        cost = torch.where(torch.isinf(cost).all(dim=(1, 2), keepdim=True), d.clone() + 1e9, cost)
    return push(agent_pos, gather_pkg(pkg_pos, idx), goal)


def swarm(data):
    """Everyone on the package nearest the goal; move to the next once it lands."""
    agent_pos, pkg_pos, _, goal = parse(data["state"])
    to_goal = (pkg_pos - goal[:, None, :]).norm(dim=-1)        # (E,M)
    target = to_goal.argmin(-1)                                 # (E,)
    idx = target[:, None].expand(-1, N)
    return push(agent_pos, gather_pkg(pkg_pos, idx), goal)


def dribble(data):
    agent_pos, pkg_pos, _, goal = parse(data["state"])
    d = (agent_pos[:, :, None, :] - pkg_pos[:, None, :, :]).norm(dim=-1)
    return push(agent_pos, gather_pkg(pkg_pos, d.argmin(-1)), goal)


def run(pol, **over):
    phys = {**cfg["env"]["physics"], **over}
    env = TransportEnv(spec, num_envs=E, device="cpu", seed=0, **phys)
    data = env.reset()
    speeds = []
    for _ in range(T):
        data, r, d, info = env.step(pol(data))
        _, _, pkg_vel, _ = parse(data["state"])
        speeds.append(pkg_vel.norm(dim=-1).mean())
    return float(info["delivered_total"].float().mean()), float(torch.stack(speeds).mean())


print(f"{args.env}: N={N}, M={M}, {T}-step episodes, {E} parallel envs")
print(f"crew size needed = {NEED}, so {N_CREWS} crews can run at once against M={M} packages")
print("threshold to move a package: k * u_mult > friction * mass "
      f"(u_mult={cfg['env']['physics']['agent_u_multiplier']}, "
      f"friction={cfg['env']['physics']['package_friction']})\n")
print(f"{'mass':>5} {"need":>4} {'v_max':>6} | {'partition':>9} {'swarm':>9} {'dribble':>9} | "
      f"{'part-swarm':>10} {'pkg speed':>9}")
print("-" * 76)
for mass in args.masses:
    fr = cfg["env"]["physics"]["package_friction"] * mass
    need = int(fr // cfg["env"]["physics"]["agent_u_multiplier"]) + 1
    for sp in args.speeds:
        v = None if sp == "none" else float(sp)
        over = dict(package_mass=mass, package_max_speed=v)
        pa, spd = run(partition, **over)
        sw, _ = run(swarm, **over)
        dr, _ = run(dribble, **over)
        flag = "  <-- partition wins" if pa > sw * 1.15 and pa > 0.2 else ""
        print(f"{mass:>5.1f} {need:>4} {sp:>6} | {pa:>9.2f} {sw:>9.2f} {dr:>9.2f} | "
              f"{pa - sw:>+10.2f} {spd:>9.3f}{flag}")
    print()
