#!/usr/bin/env python
"""THE GATE: is there a task setting where the SPECIFIC coalition matters?

Background (decisions/abhishek.md 3.14-3.18). Our ladder found that *which*
coalition forms does not matter: a constant membership matrix scores as well as
ground truth. 3.15 explained the first half of why -- friction is a fixed
subtraction, so swarming beats splitting -- and M=2 -> M=4 fixed that: coalitions
became necessary.

But a second problem survives M=4, and it is the deeper one. Every package has
the same mass and every agent the same strength, so **any balanced split is as
good as any other by symmetry**. A membership matrix only ever needs to encode
"make three groups of two", never "who with whom". A constant matrix gets most
of that for free, which may be the whole reason content never mattered.

Heterogeneous masses break the symmetry. Motion needs
``k * agent_u_multiplier > package_friction * mass``, so each package demands a
different crew size, and sending the wrong-sized crew wastes it entirely: a
2-agent crew on a 3-agent package moves nothing at all.

Policies, all sharing one dribble primitive (stand behind the package opposite
the goal, then push through it), differing ONLY in target assignment:

* **assign**    -- mass-AWARE. Works out each package's required crew, picks the
                   affordable subset, and sends exactly that many agents. This is
                   what a perfect coalition policy does when packages differ.
* **partition** -- mass-BLIND balanced crews, the old coalition policy. Splits
                   evenly without asking what each package needs.
* **swarm**     -- everyone on the package nearest the goal, serially.
* **dribble**   -- each agent to its own nearest package (uncoordinated).

`assign - partition` is the number that matters. If it is ~0, then forming the
RIGHT coalition is worth nothing over forming ANY coalition, and no amount of
training will make membership content pay.

    python scripts/coalition_gate.py --masses 2 3 4 5 --collision 0.0 0.01

Collision penalty is a reward term, not physics, so it cannot change delivery
counts; it is scored on RETURN, where it taxes agents for crowding.
"""
import argparse
import dataclasses

import torch

from dc.envs.transport import TransportEnv
from dc.train.config import load_config, spec_from_config

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--env", default="configs/env/transport_coalition.yaml")
p.add_argument("--episodes", type=int, default=64)
p.add_argument("--masses", type=float, nargs="+", default=None,
               help="per-package masses; one value = homogeneous. Default: sweep a few sets.")
p.add_argument("--strengths", type=float, nargs="+", default=None,
               help="per-agent u_multiplier; one value = identical agents")
p.add_argument("--no-respawn", action="store_true",
               help="v5: a delivered package leaves play for good (finite set)")
p.add_argument("--decay", type=float, default=None,
               help="v5: delivery bonus decays to this FLOOR by the end of the episode")
p.add_argument("--collision", type=float, nargs="+", default=[0.0],
               help="collision_penalty values to score (reward-only lever)")
p.add_argument("--steps", type=int, default=None, help="override episode_limit")
p.add_argument("--cap", type=str, nargs="+", default=["none"],
               help="package_max_speed values. Once a crew reaches v_max extra pushers add "
                    "nothing, which is SMAC's overkill: surplus agents are discarded rather "
                    "than merely redundant. Parallelism is capped by M, not N (3.23).")
p.add_argument("--crew", type=int, default=None,
               help="crew size for `partition`. Default derives it from the force threshold "
                    "k*u > friction*mass -- but 3.21 showed that threshold does NOT hold in "
                    "VMAS (a lone agent delivers, just slowly), so the real floor is whatever "
                    "finishes inside the deadline. Measure it with scripts/floor_sweep.py and "
                    "pass it here, or partition silently degenerates into swarm when the "
                    "derived crew is big enough that floor(N/crew) == 1.")
p.add_argument("--packages", type=int, default=None, help="override M")
p.add_argument("--bonus", type=float, default=None, help="override delivery_bonus")
p.add_argument("--shaping", type=float, default=None, help="override shaping_factor")
p.add_argument("--mass-reward", action="store_true",
               help="pay per unit mass delivered instead of per package")
p.add_argument("--stiction", type=float, nargs="+", default=None,
               help="minimum crew per package for it to move AT ALL (static friction). "
                    "One value per package, or one value for all. Omit = off.")
args = p.parse_args()

cfg = load_config("configs/base.yaml", args.env)
spec = spec_from_config(cfg)
if args.packages:
    spec = dataclasses.replace(spec, n_packages=args.packages,
                               state_dim=4 * spec.n_agents + 4 * args.packages + 2,
                               k_slots_override=args.packages + 1)
if args.steps:
    spec = dataclasses.replace(spec, episode_limit=args.steps)
N, M, T = spec.n_agents, spec.n_packages, spec.episode_limit
PHYS = dict(cfg["env"]["physics"])
FR = PHYS["package_friction"]
STRENGTHS = (args.strengths if args.strengths else [PHYS["agent_u_multiplier"]])
STRENGTHS = (STRENGTHS * N)[:N] if len(STRENGTHS) < N else STRENGTHS[:N]
SVEC = torch.tensor(STRENGTHS)
U = float(SVEC.mean())
PKG_R, AGENT_R = PHYS.get("package_length", 0.15) / 2, PHYS.get("agent_radius", 0.03)
DIRS = torch.tensor([[0., 0.], [0., 1.], [0., -1.], [-1., 0.], [1., 0.]])
E = args.episodes
INF = float("inf")


def crew_needed(mass):
    """Smallest k with k*U > FR*mass."""
    k = 1
    while k * U <= FR * mass:
        k += 1
    return k


def parse(state):
    e = state.shape[0]
    return (state[:, :2 * N].reshape(e, N, 2),
            state[:, 4 * N:4 * N + 2 * M].reshape(e, M, 2),
            state[:, -2:])


def to_discrete(move):
    n = move.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    scores = (move / n) @ DIRS.T
    scores[..., 0] = 0.05
    return scores.argmax(-1)


def push(agent_pos, target_pkg, goal):
    to_goal = goal[:, None, :] - target_pkg
    direction = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    hit = target_pkg - direction * (PKG_R + AGENT_R)
    to_hit = hit - agent_pos
    return to_discrete(torch.where(to_hit.norm(dim=-1, keepdim=True) < 0.05, direction, to_hit))


def gather_pkg(pkg_pos, idx):
    return torch.gather(pkg_pos[:, None].expand(-1, N, -1, -1), 2,
                        idx[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)


def _fill(agent_pos, pkg_pos, chosen, req, blind):
    """Send nearest free agents to each chosen package until it can move.

    req (E,C) is the force each package needs. `blind` ignores who is strong and
    just counts heads using the AVERAGE strength -- the mass/strength-blind
    coalition policy. Otherwise each agent contributes its real strength, so the
    crew that forms depends on WHICH agents are picked, not just how many.
    """
    C = chosen.shape[1]
    chosen_pos = torch.gather(pkg_pos, 1, chosen[..., None].expand(-1, -1, 2))
    cost = (agent_pos[:, :, None, :] - chosen_pos[:, None, :, :]).norm(dim=-1).clone()
    idx = chosen[:, :1].expand(-1, N).clone()
    acc = torch.zeros(E, C)
    rows = torch.arange(E)
    for _ in range(N):
        live = ~torch.isinf(cost).view(E, -1).all(dim=1)
        if not live.any():
            break
        flat = torch.where(live, cost.view(E, -1).argmin(dim=1), torch.zeros(E, dtype=torch.long))
        a, c = flat // C, flat % C
        idx[rows[live], a[live]] = chosen[rows[live], c[live]]
        gain = torch.full((E,), U) if blind else SVEC[a]
        acc[rows[live], c[live]] += gain[live]
        cost[rows[live], a[live], :] = INF
        done = live & (acc[rows, c] > req[rows, c])
        if done.any():
            cost[rows[done], :, c[done]] = INF
    return idx


ACTIVE = None          # (E,M) bool, refreshed each step by run()
MAKESPAN = None        # (E,) step index of the most recent delivery


def _mask_dead(score):
    """Push retired packages to the back of any ordering.

    A parked package sits 3 semidims out, so argmin-on-distance avoids it for
    free -- but _targets takes order[:, :keep], which can still reach one once
    `keep` exceeds the number remaining. Mask explicitly, do not rely on geometry.
    """
    if ACTIVE is None:
        return score
    return torch.where(ACTIVE, score, torch.full_like(score, INF))


def _targets(data, blind):
    agent_pos, pkg_pos, goal = parse(data["state"])
    mvec = torch.tensor(MASSES, dtype=torch.float)                    # (M,) the TRUE masses
    # A mass-BLIND policy cannot see WHICH package is heavy, so it assumes every
    # package weighs the fleet average. That is what makes `partition` a real
    # control under heterogeneous masses.
    #
    # BUG THIS FIXES: `blind` used to affect only _fill's per-agent strength
    # (gain = U vs SVEC[a]). With equal agent strengths SVEC[a] == U, so `blind`
    # was a NO-OP and assign was byte-identical to partition -- the gate reported
    # "mass heterogeneity does not pay" without ever being able to see an effect.
    # The second bug: the --crew path hardcoded blind=True, collapsing them even
    # when strengths DID differ.
    seen = mvec if not blind else mvec.mean().expand(mvec.shape).clone()
    req = FR * seen                                     # (M,) force the policy BELIEVES is needed
    dist = (pkg_pos - goal[:, None, :]).norm(dim=-1)                  # (E,M)
    cheap = req[None, :] / max(float(SVEC.max()), 1e-8)               # agents needed if all strong
    order = _mask_dead(cheap * 1000 + dist).argsort(dim=1)
    if STIC is not None:
        # Under stiction the breakaway crew IS the physical requirement, so a
        # mass-aware policy sizes each crew to it. A blind policy only knows the
        # AVERAGE requirement and spreads that evenly -- which is why it strands
        # agents on packages that can never move.
        sv = torch.tensor(STIC, dtype=torch.float)
        crew_k = sv if not blind else sv.mean().round().clamp(min=1.0).expand(sv.shape).clone()
        budget = crew_k[order].cumsum(dim=1) <= N
        keep = max(1, int(budget.sum(dim=1).clamp(min=1).max().item()))
        chosen = order[:, :keep]
        reqs = crew_k[chosen] * U - 1e-6
        idx = _fill(agent_pos, pkg_pos, chosen, reqs, blind)
    elif args.crew:                     # measured floor replaces the (false) force threshold
        # Mass-aware: scale the measured floor by this package's mass vs average.
        # Under `blind` every `seen` is the mean, so crew_k is flat at args.crew.
        crew_k = (args.crew * seen / float(mvec.mean())).round().clamp(min=1.0)   # (M,)
        budget = crew_k[order].cumsum(dim=1) <= N
        keep = max(1, int(budget.sum(dim=1).clamp(min=1).max().item()))
        chosen = order[:, :keep]
        reqs = crew_k[chosen] * U - 1e-6
        idx = _fill(agent_pos, pkg_pos, chosen, reqs, blind)
    else:
        budget = (req[order] / U).ceil().cumsum(dim=1) <= N
        keep = max(1, int(budget.sum(dim=1).clamp(min=1).max().item()))
        chosen = order[:, :keep]
        idx = _fill(agent_pos, pkg_pos, chosen, req[chosen], blind)
    return push(agent_pos, gather_pkg(pkg_pos, idx), goal)


def assign(data):
    """Mass- AND strength-aware: the right agents, in the right numbers."""
    return _targets(data, blind=False)


def partition(data):
    """Blind balanced crews: counts heads at average strength, ignores who."""
    return _targets(data, blind=True)


def swarm(data):
    agent_pos, pkg_pos, goal = parse(data["state"])
    tgt = _mask_dead((pkg_pos - goal[:, None, :]).norm(dim=-1)).argmin(-1)
    return push(agent_pos, gather_pkg(pkg_pos, tgt[:, None].expand(-1, N)), goal)


def dribble(data):
    agent_pos, pkg_pos, goal = parse(data["state"])
    d = (agent_pos[:, :, None, :] - pkg_pos[:, None, :, :]).norm(dim=-1)
    if ACTIVE is not None:
        d = torch.where(ACTIVE[:, None, :].expand_as(d), d, torch.full_like(d, INF))
    return push(agent_pos, gather_pkg(pkg_pos, d.argmin(-1)), goal)


def serial(data):
    """All N agents on ONE package at a time, heaviest first.

    The honest floor for "does splitting beat not splitting". Under a decayed
    reward, finishing packages one at a time with the whole fleet may simply win,
    and if it does the v5 design is dead for the price of a gate run. `swarm` is
    not a substitute: it targets the package nearest the GOAL and never considers
    mass, so it says nothing about ordering by weight.
    """
    agent_pos, pkg_pos, goal = parse(data["state"])
    mvec = torch.tensor(MASSES, dtype=torch.float).expand(pkg_pos.shape[0], -1)
    tgt = _mask_dead(-mvec).argmin(-1)
    return push(agent_pos, gather_pkg(pkg_pos, tgt[:, None].expand(-1, N)), goal)


def run(pol, **over):
    global ACTIVE, MAKESPAN
    over = {**over, "agent_u_multiplier": STRENGTHS}
    env = TransportEnv(spec, num_envs=E, device="cpu", seed=0, **{**PHYS, **over})
    data = env.reset()
    ACTIVE = torch.ones(E, M, dtype=torch.bool)
    MAKESPAN = torch.zeros(E)
    total = torch.zeros(E)
    # Mass-weighted deliveries: under a count-based reward every package is worth
    # 1, so a heavy package is a TRAP (same payoff, far more agent-seconds). This
    # accumulates sum(mass of each package delivered), which is the payoff a
    # mass-weighted reward would pay. delivered_mask is (E,M) for THIS step.
    mvec = torch.tensor(MASSES, dtype=torch.float)
    mass_del = torch.zeros(E)
    for t in range(T):
        data, r, d, info = env.step(pol(data))
        total += r.reshape(E, -1)[:, 0].float() if r.ndim > 1 else r.float()
        hit = info["delivered_mask"]
        mass_del += (hit.float() * mvec).sum(-1)
        MAKESPAN = torch.where(hit.any(-1), torch.full_like(MAKESPAN, float(t)), MAKESPAN)
        ACTIVE = info.get("active", ACTIVE)
    # completion: fraction of the package SET delivered. Under respawn a package
    # can be delivered repeatedly, so raw counts are THROUGHPUT, not completion --
    # clamp so the two readings can never be confused.
    done_frac = float((info["delivered_total"].float() / M).clamp(max=1.0).mean())
    return (float(info["delivered_total"].float().mean()), float(total.mean()),
            float(mass_del.mean()), done_frac, float(MAKESPAN.mean()))


# --env is the source of truth for physics. A flag overrides it; absent a flag
# we take the yaml's value, and only if the yaml is silent do we fall back to
# the built-in sweep. Before this, --env supplied N/M/T and the *display* line
# while package_mass, package_max_speed, package_stiction_crew and
# delivery_bonus_mass_scaled silently came from gate defaults -- so the header
# announced "crews needed [1, 2, 3, 3]" while STIC was None and no crew was
# required at all. Four parameters, each of which produced a plausible wrong
# number at least once. 3.33 only replicated once all four were passed by hand.
def _as_list(v):
    """Physics fields are scalar OR per-package in the yamls: v2 writes
    `package_mass: 3.0`, v4 writes `package_mass: [1.5, 3.0, 4.5, 4.5]`.
    Both are valid; a scalar means "same for every package"."""
    if v is None:
        return None
    return list(v) if isinstance(v, (list, tuple)) else [float(v)]

_YAML_MASS = _as_list(PHYS.get("package_mass"))
SETS = ([args.masses] if args.masses else
        [_YAML_MASS] if _YAML_MASS else
        [[3.0] * M, [2.0, 3.0, 4.0, 5.0][:M], [2.0, 2.0, 5.0, 5.0][:M]])

MASS_REWARD = bool(args.mass_reward or PHYS.get("delivery_bonus_mass_scaled", False))
if args.cap == ["none"] and PHYS.get("package_max_speed") is not None:
    args.cap = [str(PHYS["package_max_speed"])]

print(f"{args.env}: N={N}, M={M}, {T}-step episodes, {E} parallel envs")
print(f"agent strengths {STRENGTHS}  (mean {U:.2f})")
print(f"a package moves once summed crew strength > {FR}*mass\n")
POLS = [("assign", assign), ("partition", partition), ("swarm", swarm),
        ("dribble", dribble), ("serial", serial)]
for masses in SETS:
    MASSES = list(masses) + [masses[-1]] * (M - len(masses))
    MASSES = MASSES[:M]
    _stic_src = args.stiction or _as_list(PHYS.get("package_stiction_crew"))
    STIC = None
    if _stic_src:
        _s = [int(x) for x in _stic_src]
        STIC = (_s + [_s[-1]] * M)[:M]
    needs = [round(FR * m / U + 0.5) for m in MASSES]
    label = "homogeneous" if len(set(MASSES)) == 1 else "heterogeneous"
    print(f"masses {MASSES}  ->  crews needed {needs}  (sum {sum(needs)} vs N={N})   [{label}]")
    # Report what is actually SIMULATED, not what the yaml asked for. `needs`
    # above is derived from mass alone and is display-only; STIC is the hard
    # minimum crew that _targets enforces. When STIC is None there is no
    # breakaway threshold at all -- the coalition-critical mechanism is absent
    # and every ratio below is measuring a different task than v3/v4 describe.
    print(f"  ENFORCED: stiction crew {STIC if STIC else 'NONE -- no hard crew threshold!'}"
          f" | mass-scaled reward {MASS_REWARD}"
          f" | bonus {args.bonus if args.bonus else PHYS.get('delivery_bonus')}"
          f" | shaping {args.shaping if args.shaping is not None else PHYS.get('shaping_factor')}")
    for coll in args.collision:
        for capstr in args.cap:
          cap = None if capstr == "none" else float(capstr)
          res = {n: run(f, package_mass=MASSES, collision_penalty=coll,
                        package_max_speed=cap, package_stiction_crew=STIC,
                        delivery_bonus_mass_scaled=MASS_REWARD,
                        package_respawn=not args.no_respawn,
                        **({"delivery_decay_floor": args.decay} if args.decay is not None else {}),
                        **({"delivery_bonus": args.bonus} if args.bonus else {}),
                        **({"shaping_factor": args.shaping} if args.shaping is not None else {}))
                 for n, f in POLS}
          head = f"  coll={coll:<5} cap={capstr:<5}"
          print(f"{head} {'':<4}" + "".join(f"{n:>12}" for n, _ in POLS))
          print(f"{'':<24}deliveries" + "".join(f"{res[n][0]:>12.2f}" for n, _ in POLS))
          print(f"{'':<24}return    " + "".join(f"{res[n][1]:>12.1f}" for n, _ in POLS))
          print(f"{'':<24}mass deliv" + "".join(f"{res[n][2]:>12.2f}" for n, _ in POLS))
          if args.no_respawn:
              print(f"{'':<24}completion" + "".join(f"{res[n][3]:>12.2f}" for n, _ in POLS))
              print(f"{'':<24}makespan  " + "".join(f"{res[n][4]:>12.0f}" for n, _ in POLS))
          a_p = res["assign"][2] - res["partition"][2]
          print(f"{'':<24}assign - partition:  count {res['assign'][0] - res['partition'][0]:+.2f}"
                f"   MASS {a_p:+.2f}")
          ap_ratio = res["assign"][1] / (res["partition"][1] or 1e-9)
          print(f"{'':<24}assign / partition = {ap_ratio:.2f}x"
                f"   (v4 reference: 2.05x)   assign / swarm = "
                f"{res['assign'][1] / (res['swarm'][1] or 1e-9):.2f}x")
          sw = res["swarm"][0] or 1e-9
          print(f"{'':<24}partition / swarm = {res['partition'][0] / sw:.2f}x"
                f"   partition / dribble = {res['partition'][0] / (res['dribble'][0] or 1e-9):.2f}x")
    print()
