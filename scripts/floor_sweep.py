"""Can we give the task a real MINIMUM crew size?

The cap (capcurve.py) flattens t(k) for k >= 2, so surplus agents are wasted --
the overkill analogue works. But the throughput optimum is still k=1, because a
lone agent delivers anyway (3.21). A genuine interior optimum needs BOTH:
  (a) k < k_min simply fails, and
  (b) k > k_min buys nothing.
(b) is solved. This tests (a): does a heavier package actually stop one agent,
or does VMAS's per-step kick to a stationary body creep it home regardless?
"""
import sys
sys.path.insert(0, "/tmp/claude-1000/s/784656142207/scratchpad/envwork/src")
import torch
from dc.contracts import EnvSpec
from dc.envs.transport import TransportEnv, state_dim_for

N, M, DIST, E, T = 12, 4, 1.0, 16, 400
U, FR = 2.0, 0.93
PKG_R, AGENT_R = 0.075, 0.03
DIRS = torch.tensor([[0., 0.], [0., 1.], [0., -1.], [-1., 0.], [1., 0.]])
spec = EnvSpec(n_agents=N, n_packages=M, obs_dim=16, state_dim=state_dim_for(N, M),
               x_dim=7, n_actions=5, episode_limit=T, k_slots_override=M + 1)


def curve(mass, cap, kmax=7):
    env = TransportEnv(spec, num_envs=E, device="cpu", seed=0, package_mass=mass,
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
    for k in range(1, kmax + 1):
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


print(f"T={T} steps is the deadline; '--' means it never delivered in that budget.")
print("theory k_min = smallest k with k*2.0 > 0.93*mass\n")
for cap in (None, 0.12):
    print(f"########## package_max_speed = {cap}")
    print(f"{'mass':>6} {'k_min':>6} " + "".join(f"{('k=' + str(k)):>7}" for k in range(1, 8)))
    print("-" * 62)
    for mass in (3.0, 5.5, 8.0, 12.0, 18.0, 26.0):
        c = curve(mass, cap)
        kmin = 1
        while kmin * U <= FR * mass:
            kmin += 1
        print(f"{mass:>6.1f} {kmin:>6} " + "".join(f"{(c.get(k) or '--'):>7}" for k in range(1, 8)))
    print()
