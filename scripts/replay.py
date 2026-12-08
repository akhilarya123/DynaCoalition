#!/usr/bin/env python
"""Replay a trained checkpoint and animate one episode.

    python scripts/replay.py experiments/grid/full_n6_s0 --episodes 32 --out figures/replay

Loads ``<run>/checkpoints/latest.pt``, plays ``--episodes`` greedy episodes in
parallel, picks the one that delivered the most packages, and writes a GIF.

Why not VMAS's own renderer: it needs OpenGL/pyglet, and it draws six identical
circles. This one colours each agent by **which coalition slot it is in** at that
timestep, which is the thing the project is actually about -- you can watch
coalitions form, hold and switch. Slot 0 (the background slot) is grey.

Everything drawn comes from the rollout itself: agent positions from
``batch["positions"]``, package and goal positions decoded out of
``batch["state"]`` (layout: 4N agent pos+vel, 4M package pos+vel, 2 goal).
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="a run directory containing checkpoints/latest.pt")
    p.add_argument("--episodes", type=int, default=32, help="greedy episodes to sample; the best is drawn")
    p.add_argument("--out", default="figures/replay")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--episode", type=int, default=None, help="draw this episode index instead")
    p.add_argument("--pick", choices=("best", "median", "worst"), default="best",
                   help="best = most deliveries (what the policy can do); median = a TYPICAL "
                        "episode, which is the honest one to look at, since the best episode "
                        "of 32 is a tail sample")
    p.add_argument("--title", default=None)
    p.add_argument("--name", default=None, help="output filename stem; defaults to the run dir name")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import yaml
    from matplotlib import animation
    from matplotlib.patches import Rectangle

    from dc.contracts import resolve
    from dc.seeding import set_seed
    from dc.train.config import spec_from_config
    from dc.train.loop import Trainer

    run = Path(args.run)
    ckpt = run / "checkpoints" / "latest.pt"
    if not ckpt.exists():
        raise SystemExit(f"no checkpoint at {ckpt}")
    cfg = yaml.safe_load((run / "config.yaml").read_text())

    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    spec = spec_from_config(cfg)
    physics = dict((cfg.get("env") or {}).get("physics") or {})
    EnvClass = resolve((cfg.get("env") or {}).get("target", "dc.envs.transport:TransportEnv"))
    # eval seed offset matches scripts/train.py, so these are evaluation layouts
    env = EnvClass(spec, num_envs=args.episodes, device="cpu", seed=seed + 10_000, **physics)

    # Trainer writes a logger dir; keep it out of experiments/.
    tmp_root = Path("/tmp/claude-1000/s/784656142207/scratchpad/replay_runs")
    trainer = Trainer(cfg, spec, env, eval_env=env, device=torch.device("cpu"), run_root=str(tmp_root))
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    trainer.agent.load_state_dict(state["agent"])
    trainer.mixer.load_state_dict(state["mixer"])
    trainer.env_step = int(state.get("env_step", 0))
    trainer.agent.eval()
    trainer.mixer.eval()

    with torch.no_grad():
        batch, extras = trainer.rollout(env, epsilon=0.0)
        q, h = trainer.agent(batch["obs"])
        q_sel = q[:, :-1].gather(-1, batch["actions"]).squeeze(-1)
        _, S, _ = trainer.mixer(
            q_sel, h[:, :-1], batch["agent_features"][:, :-1], batch["state"][:, :-1],
            batch["positions"][:, :-1], gt=batch["gt_coalitions"][:, :-1],
            mask=batch["mask"], temperature=0.5,
        )

    delivered = extras["delivered_total"].cpu().numpy()
    order = np.argsort(delivered, kind="stable")
    if args.episode is not None:
        idx = int(args.episode)
    elif args.pick == "best":
        idx = int(order[-1])
    elif args.pick == "worst":
        idx = int(order[0])
    else:
        idx = int(order[len(order) // 2])
    print(f"{run.name} @ {trainer.env_step:,} steps | deliveries/episode: "
          f"mean {delivered.mean():.2f}, median {float(np.median(delivered)):.1f}, "
          f"best {delivered.max():.0f} | drawing {args.pick} = episode {idx} "
          f"({int(delivered[idx])} delivered)")

    N, M = spec.n_agents, spec.n_packages
    st = batch["state"][idx].cpu().numpy()            # (T+1, state_dim)
    apos = batch["positions"][idx].cpu().numpy()      # (T+1, N, 2)
    ppos = st[:, 4 * N: 4 * N + 2 * M].reshape(-1, M, 2)
    goal = st[:, 4 * N + 4 * M: 4 * N + 4 * M + 2]
    T = min(len(apos), len(ppos)) - 1
    slot = (np.full((T, N), -1) if S is None
            else S[idx, :T].argmax(-1).cpu().numpy())
    k1 = 1 if S is None else S.shape[-1]

    half = max(physics.get("package_length", 0.15), physics.get("package_width", 0.15)) / 2
    grad = plt.get_cmap("tab10")
    colors = ["0.65"] + [grad(i % 10) for i in range(max(1, k1 - 1))]

    # Packages are the SAME physical size but different mass, so weight is shown
    # by shade (darker = heavier) and by the minimum crew printed on the box --
    # never by drawing them bigger, which would misstate the collision geometry.
    def _per_pkg(v, default):
        if v is None:
            return [default] * M
        v = list(v) if isinstance(v, (list, tuple)) else [v] * M
        return (v + [v[-1]] * M)[:M]

    masses = _per_pkg(physics.get("package_mass"), 3.0)
    crews = _per_pkg(physics.get("package_stiction_crew"), None)
    lo, hi = min(masses), max(masses)
    shade = plt.get_cmap("OrRd")
    box_cols = [shade(0.45 + 0.45 * ((m - lo) / (hi - lo) if hi > lo else 0.5)) for m in masses]

    fig, ax = plt.subplots(figsize=(6.2, 6.4))
    lim = 1.0 + 2 * physics.get("agent_radius", 0.03) + 2 * half + 0.05
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    gcirc = plt.Circle((0, 0), physics.get("goal_radius", 0.15), color="lightgreen", zorder=0)
    ax.add_patch(gcirc)
    boxes = [Rectangle((0, 0), 2 * half, 2 * half, facecolor=box_cols[m],
                       edgecolor="0.25", linewidth=0.8, zorder=1) for m in range(M)]
    for b in boxes:
        ax.add_patch(b)
    crew_tags = [ax.text(0, 0, "" if crews[m] is None else str(int(crews[m])),
                         ha="center", va="center", fontsize=11, fontweight="bold",
                         color="white", zorder=2) for m in range(M)]
    counter = ax.text(0.02, 0.975, "", transform=ax.transAxes, ha="left", va="top",
                      fontsize=13, fontweight="bold", color="#191919", zorder=5)
    # cumulative deliveries per timestep, from the rollout's own event log
    _events = extras["deliveries"][idx]
    _cum = np.zeros(T + 2, dtype=int)
    for _t, _pkg in _events:
        if 0 <= int(_t) <= T:
            _cum[int(_t):] += 1
    dots = ax.scatter(apos[0, :, 0], apos[0, :, 1], s=120, zorder=3,
                      edgecolors="black", linewidths=0.7)
    title = ax.set_title("", fontsize=11)
    if S is not None:
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], marker="o", ls="", markersize=8, color=colors[0],
                                  markeredgecolor="k", label="no coalition")]
                          + [Line2D([], [], marker="o", ls="", markersize=8, color=colors[c],
                                    markeredgecolor="k", label=f"coalition {c}")
                             for c in range(1, k1)],
                  loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8)
        ax.text(1.01, 0.42, "number on a box =\nrobots needed to\nmove it at all\n\ndarker = heavier",
                transform=ax.transAxes, fontsize=8, va="top", color="0.25")
    fig.tight_layout()

    name = args.title or f"{cfg.get('algo', run.name)}  —  {run.name}"

    def draw(t: int):
        gcirc.center = (goal[t, 0], goal[t, 1])
        for m, b in enumerate(boxes):
            b.set_xy((ppos[t, m, 0] - half, ppos[t, m, 1] - half))
            crew_tags[m].set_position((ppos[t, m, 0], ppos[t, m, 1]))
        counter.set_text(f"delivered: {int(_cum[t])}")
        dots.set_offsets(apos[t])
        dots.set_facecolors([colors[max(0, slot[t, i])] if S is not None else "tab:blue"
                             for i in range(N)])
        title.set_text(f"{name}\nstep {t}/{T}   delivered this episode: {int(delivered[idx])}")
        return [gcirc, *boxes, *crew_tags, counter, dots, title]

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    gif = out / f"{args.name or run.name}_{args.pick}_ep{idx}.gif"
    anim = animation.FuncAnimation(fig, draw, frames=T, interval=1000 // args.fps, blit=False)
    anim.save(gif, writer=animation.PillowWriter(fps=args.fps))
    plt.close(fig)
    print(f"wrote {gif}")


if __name__ == "__main__":
    main()
