"""t(k): steps for k agents to dribble ONE package to the goal from distance 1.0.

Uses the same closed-loop dribble primitive as the gate (get behind the package
opposite the goal, then push through it) so agents keep contact instead of
sliding off, which a fixed action does not.
"""
import sys
sys.path.insert(0, "/tmp/claude-1000/s/784656142207/scratchpad/envwork/src")
import torch
from dc.contracts import EnvSpec
from dc.envs.transport import TransportEnv, state_dim_for

N, M, DIST, E, T = 12, 4, 1.0, 16, 600
U, FR, MASS = 2.0, 0.93, 3.0
GOAL_R, PKG_R, AGENT_R = 0.15, 0.075, 0.03
DIRS = torch.tensor([[0., 0.], [0., 1.], [0., -1.], [-1., 0.], [1., 0.]])
spec = EnvSpec(n_agents=N, n_packages=M, obs_dim=16, state_dim=state_dim_for(N, M),
               x_dim=7, n_actions=5, episode_limit=T, k_slots_override=M + 1)
env = TransportEnv(spec, num_envs=E, device="cpu", seed=0, package_mass=MASS,
                   agent_u_multiplier=U, package_friction=FR,
                   shaping_factor=0.0, delivery_bonus=0.0, collision_penalty=0.0)
sc = env.scenario


def act(k):
    ap = sc.agent_pos()                      # (E,N,2)
    tgt = sc.packages[0].state.pos[:, None, :]      # (E,1,2)
    goal = sc.goal.state.pos[:, None, :]
    d = goal - tgt
    dirn = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    hit = tgt - dirn * (PKG_R + AGENT_R)
    to_hit = hit - ap
    move = torch.where(to_hit.norm(dim=-1, keepdim=True) < 0.05, dirn.expand_as(ap), to_hit)
    n = move.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    sc_ = (move / n) @ DIRS.T
    sc_[..., 0] = 0.05
    a = sc_.argmax(-1)
    a[:, k:] = 0                              # idle agents stay put
    return a


rows = []
for k in range(1, N + 1):
    env.reset()
    for j, p in enumerate(sc.packages):
        p.state.pos[:] = torch.tensor([[-DIST, 0.0] if j == 0 else [1.9, 1.5 + 0.12 * j]] * E)
        p.state.vel[:] = 0.0
    sc.goal.state.pos[:] = torch.tensor([[0.0, 0.0]] * E)
    for i, a in enumerate(sc.world.agents):
        a.state.pos[:] = torch.tensor([[-DIST - 0.25, -0.25 + 0.05 * i]] * E)
        a.state.vel[:] = 0.0
    steps, vmax = None, 0.0
    for s in range(T):
        _, _, _, info = env.step(act(k))
        vmax = max(vmax, float(sc.packages[0].state.vel.norm(dim=-1).mean()))
        # delivery teleports the package (respawn), so count the delivery itself
        if float((info["delivered_total"] >= 1).float().mean()) > 0.9:
            steps = s + 1
            break
    rows.append((k, k * U - FR * MASS, steps, vmax))

t = {k: s for k, _, s, _ in rows if s}
print(f"mass {MASS}, friction force {FR*MASS:.2f}, each agent adds {U}; push 1.0 units to goal\n")
print(f"{'k':>3} {'net force':>10} {'steps':>7} {'peak v':>8} {'speedup vs k=2':>15}")
print("-" * 50)
for k, net, steps, pv in rows:
    sp = f"{t[2]/steps:>14.2f}x" if steps and 2 in t else f"{'--':>15}"
    print(f"{k:>3} {net:>10.2f} {(steps if steps else 'never'):>7} {pv:>8.4f} {sp}")

print("\n  throughput = floor(N/k) / t(k).  swarm = all N on one package.")
for Nn in (6, 12, 24):
    opts = [(k, (Nn // k) / t[k]) for k in t if k <= Nn and Nn // k >= 1]
    if not opts or Nn not in t:
        print(f"\n  N={Nn}: swarm time unknown"); continue
    swarm = 1.0 / t[Nn]
    best = max(opts, key=lambda x: x[1])
    print(f"\n  N={Nn}:  swarm(k={Nn}) = {swarm:.5f}")
    for k, thr in sorted(opts):
        print(f"    crew {k:>2}: {Nn//k:>2} crews / {t[k]:>3} steps = {thr:.5f}  "
              f"ratio {thr/swarm:>5.2f}x" + ("   <-- best" if k == best[0] else ""))
