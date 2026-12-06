"""Does a package speed cap make the payoff in crew size NON-MONOTONE?

Without a cap, t(k) falls forever: an extra pusher always helps, so the only
wrong coalition is a too-small one and membership content has nothing to encode
(3.20). A cap is the physics analogue of SMAC's overkill: once a crew reaches
v_max, surplus agents are wasted. If that works, throughput(k) = floor(N/k)/t(k)
gets a genuine interior optimum.
"""
import sys
sys.path.insert(0, "/tmp/claude-1000/s/784656142207/scratchpad/envwork/src")
import torch
from dc.contracts import EnvSpec
from dc.envs.transport import TransportEnv, state_dim_for

N, M, DIST, E, T = 12, 4, 1.0, 16, 800
U, FR, MASS = 2.0, 0.93, 3.0
PKG_R, AGENT_R = 0.075, 0.03
DIRS = torch.tensor([[0., 0.], [0., 1.], [0., -1.], [-1., 0.], [1., 0.]])
spec = EnvSpec(n_agents=N, n_packages=M, obs_dim=16, state_dim=state_dim_for(N, M),
               x_dim=7, n_actions=5, episode_limit=T, k_slots_override=M + 1)


def curve(cap):
    env = TransportEnv(spec, num_envs=E, device="cpu", seed=0, package_mass=MASS,
                       agent_u_multiplier=U, package_friction=FR, package_max_speed=cap,
                       shaping_factor=0.0, delivery_bonus=0.0, collision_penalty=0.0)
    sc = env.scenario

    def act(k):
        ap = sc.agent_pos()
        tgt = sc.packages[0].state.pos[:, None, :]
        d = sc.goal.state.pos[:, None, :] - tgt
        dirn = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        to_hit = (tgt - dirn * (PKG_R + AGENT_R)) - ap
        move = torch.where(to_hit.norm(dim=-1, keepdim=True) < 0.05, dirn.expand_as(ap), to_hit)
        s = (move / move.norm(dim=-1, keepdim=True).clamp(min=1e-8)) @ DIRS.T
        s[..., 0] = 0.05
        a = s.argmax(-1)
        a[:, k:] = 0
        return a

    out = {}
    for k in range(1, N + 1):
        env.reset()
        for j, p in enumerate(sc.packages):
            p.state.pos[:] = torch.tensor([[-DIST, 0.0] if j == 0 else [1.9, 1.5 + 0.12 * j]] * E)
            p.state.vel[:] = 0.0
        sc.goal.state.pos[:] = torch.tensor([[0.0, 0.0]] * E)
        for i, a in enumerate(sc.world.agents):
            a.state.pos[:] = torch.tensor([[-DIST - 0.25, -0.25 + 0.05 * i]] * E)
            a.state.vel[:] = 0.0
        for s in range(T):
            _, _, _, info = env.step(act(k))
            if float((info["delivered_total"] >= 1).float().mean()) > 0.9:
                out[k] = s + 1
                break
    return out


CAPS = [None, 0.20, 0.15, 0.12, 0.10]
curves = {c: curve(c) for c in CAPS}
print(f"{'k':>3}" + "".join(f"{('cap ' + str(c)):>12}" for c in CAPS))
print("-" * (3 + 12 * len(CAPS)))
for k in range(1, N + 1):
    print(f"{k:>3}" + "".join(f"{curves[c].get(k, 0) or '--':>12}" for c in CAPS))

print("\nthroughput = floor(N/k)/t(k), normalised so swarm(k=N) = 1.00")
for Nn in (6, 12):
    print(f"\n  N={Nn}")
    print(f"{'  cap':>8}" + "".join(f"{('k=' + str(k)):>9}" for k in range(1, Nn + 1)) + f"{'best k':>9}")
    for c in CAPS:
        t = curves[c]
        if Nn not in t:
            print(f"{str(c):>8}   swarm time missing"); continue
        sw = 1.0 / t[Nn]
        vals, best, bv = [], None, -1
        for k in range(1, Nn + 1):
            if k in t:
                v = (Nn // k) / t[k] / sw
                vals.append(f"{v:>9.2f}")
                if v > bv:
                    bv, best = v, k
            else:
                vals.append(f"{'--':>9}")
        print(f"{str(c):>8}" + "".join(vals) + f"{best:>9}")
