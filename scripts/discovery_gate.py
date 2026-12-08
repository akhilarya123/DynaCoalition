"""Scripted-policy gate for the VMAS `discovery` scenario.

Same question as scripts/coalition_gate.py asks of transport, ported to a task
whose threshold is a HEAD COUNT, not a mass:

    a target is collected when >= k agents are inside covering_range AT ONCE.

Three scripted policies, no learning:

  assign     agents are split into fixed crews of exactly k; each crew drives to
             its own distinct uncollected target. This is the policy a correct
             coalition structure would implement.
  partition  every agent goes to its OWN nearest uncollected target, one agent
             per target, crews never form. Spreading WITHOUT grouping.
             assign/partition answers "does who-with-whom matter?"
  swarm      all N agents drive to the single nearest uncollected target as one
             blob, collect it, move on. Organised piling-on.
             assign/swarm answers "does splitting beat piling on?"

Both ratios must clear 1.0 for the task to be worth training on. v4's transport
scores 2.05x / 1.45x; v5 died because swarm BEAT assign (ratio < 1.0).

Score is targets collected within T steps, plus makespan of the last collection.
targets_respawn is forced False: a collected target is gone, and an ignored one
is forfeited at the episode end. That permanent loss is the opportunity cost the
transport task never had.
"""
from __future__ import annotations

import argparse
import itertools

import torch
import vmas

p = argparse.ArgumentParser()
p.add_argument("--agents", type=int, nargs="+", default=[6])
p.add_argument("--targets", type=int, nargs="+", default=[8])
p.add_argument("--crew", type=int, nargs="+", default=[2, 3])
p.add_argument("--steps", type=int, nargs="+", default=[200])
p.add_argument("--range", type=float, default=0.25)
p.add_argument("--envs", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

FAR = 5.0  # collected targets are teleported to ~-1000; anything past this is gone


def make(n, m, k, seed):
    return vmas.make_env(
        scenario="discovery", num_envs=args.envs, device="cpu", seed=seed,
        continuous_actions=True, n_agents=n, n_targets=m, agents_per_target=k,
        targets_respawn=False, shared_reward=True, covering_range=args.range,
    )


def positions(sc):
    a = torch.stack([x.state.pos for x in sc.world.agents], 1)   # (E, N, 2)
    t = torch.stack([x.state.pos for x in sc._targets], 1)       # (E, M, 2)
    return a, t


def alive(t):
    """(E, M) bool: target still on the field."""
    return t.abs().max(-1).values < FAR


def drive(a_pos, dest):
    """Unit-speed proportional controller toward dest; (E, N, 2) -> list of (E,2)."""
    d = dest - a_pos
    n = d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    act = (d / n).clamp(-1.0, 1.0)
    return [act[:, i] for i in range(act.shape[1])]


def _nearest_alive(src, t_pos, ok, taken=None):
    """src (E,2) or (E,C,2); returns index (E,) / (E,C) of nearest alive target."""
    single = src.dim() == 2
    if single:
        src = src[:, None]
    d = torch.cdist(src, t_pos)                       # (E, C, M)
    bad = ~ok[:, None, :].expand_as(d)
    if taken is not None:
        bad = bad | taken[:, None, :].expand_as(d)
    d = d.masked_fill(bad, float("inf"))
    idx = d.argmin(-1)
    # if every target is masked, fall back to any alive one
    none = torch.isinf(d.min(-1).values)
    if none.any():
        fb = ok.float().argmax(-1)[:, None].expand_as(idx)
        idx = torch.where(none, fb, idx)
    return idx[:, 0] if single else idx


def pol_assign(sc, crews):
    a_pos, t_pos = positions(sc)
    ok = alive(t_pos)
    cen = torch.stack([a_pos[:, c].mean(1) for c in crews], 1)    # (E, C, 2)
    E, C = cen.shape[:2]
    taken = torch.zeros_like(ok)
    tgt = torch.zeros(E, C, dtype=torch.long)
    # greedy, one distinct target per crew
    for j in range(C):
        tgt[:, j] = _nearest_alive(cen[:, j], t_pos, ok, taken)
        taken.scatter_(1, tgt[:, j : j + 1], True)
    dest = torch.zeros_like(a_pos)
    for j, c in enumerate(crews):
        g = t_pos.gather(1, tgt[:, j, None, None].expand(-1, 1, 2))[:, 0]
        for i in c:
            dest[:, i] = g
    return drive(a_pos, dest)


def pol_partition(sc, crews):
    a_pos, t_pos = positions(sc)
    ok = alive(t_pos)
    E, N = a_pos.shape[:2]
    taken = torch.zeros_like(ok)
    dest = torch.zeros_like(a_pos)
    for i in range(N):
        idx = _nearest_alive(a_pos[:, i], t_pos, ok, taken)
        taken.scatter_(1, idx[:, None], True)
        dest[:, i] = t_pos.gather(1, idx[:, None, None].expand(-1, 1, 2))[:, 0]
    return drive(a_pos, dest)


def pol_swarm(sc, crews):
    a_pos, t_pos = positions(sc)
    ok = alive(t_pos)
    cen = a_pos.mean(1)
    idx = _nearest_alive(cen, t_pos, ok)
    g = t_pos.gather(1, idx[:, None, None].expand(-1, 1, 2))[:, 0]
    return drive(a_pos, g[:, None].expand_as(a_pos))


POLS = {"assign": pol_assign, "partition": pol_partition, "swarm": pol_swarm}


def crews_of(n, k):
    cs = [list(range(i, min(i + k, n))) for i in range(0, n, k)]
    return [c for c in cs if len(c) == k] or [list(range(n))]


def run(pol, n, m, k, T):
    env = make(n, m, k, args.seed)
    env.reset()
    sc = env.scenario
    crews = crews_of(n, k)
    make_span = torch.zeros(args.envs)
    prev = torch.zeros(args.envs)
    for t in range(T):
        env.step(POLS[pol](sc, crews))
        got = sc.all_time_covered_targets.float().sum(-1)
        make_span = torch.where(got > prev, torch.full_like(make_span, float(t)), make_span)
        prev = got
    return float(prev.mean()), float(make_span.mean()), len(crews)


print(f"discovery gate | covering_range={args.range} envs={args.envs} "
      f"respawn=False  (collected targets are gone for good)")
print(f"{'N':>3} {'M':>3} {'k':>2} {'T':>4} {'crews':>5} | "
      f"{'assign':>7} {'partition':>9} {'swarm':>7} | "
      f"{'a/p':>6} {'a/s':>6} | {'makespan':>8}")
for n, m, k, T in itertools.product(args.agents, args.targets, args.crew, args.steps):
    if k > n:
        continue
    res = {p: run(p, n, m, k, T) for p in POLS}
    a, pt, s = res["assign"][0], res["partition"][0], res["swarm"][0]
    ap = a / pt if pt > 1e-9 else float("inf")
    as_ = a / s if s > 1e-9 else float("inf")
    print(f"{n:>3} {m:>3} {k:>2} {T:>4} {res['assign'][2]:>5} | "
          f"{a:>7.2f} {pt:>9.2f} {s:>7.2f} | {ap:>6.2f} {as_:>6.2f} | {res['assign'][1]:>8.0f}",
          flush=True)
