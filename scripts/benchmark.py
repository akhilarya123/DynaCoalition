#!/usr/bin/env python
"""Throughput benchmark: how many env steps per second, at what num_envs.

This is what sizes the training budget (EXPERIMENT_PLAN.md Section 4). It
reports collection alone and collection plus a learner step, because the two
scale differently: collection is environment-bound and parallelises across envs,
while a learner step is a fixed cost per round.

    python scripts/benchmark.py --env configs/env/transport_n12.yaml
    python scripts/benchmark.py --env configs/env/transport_n12.yaml --num-envs 32 128
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from dc.contracts import resolve
from dc.seeding import set_seed
from dc.train.config import load_config, spec_from_config
from dc.train.loop import Trainer
from dc.train.replay import memory_estimate_mb

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=str(REPO / "configs/base.yaml"))
    p.add_argument("--env", default=None)
    p.add_argument("--algo", default=str(REPO / "configs/algo/qmix.yaml"))
    p.add_argument("--num-envs", type=int, nargs="+", default=[8, 32, 128])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--stub", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--run-root", default="/tmp/dc-benchmark")
    args = p.parse_args()

    cfg = load_config(args.base, args.env, args.algo)
    set_seed(0)
    spec = spec_from_config(cfg)

    from dc.device import get_device

    device = get_device(args.device or cfg.get("device", "auto"))
    physics = {} if args.stub else dict((cfg.get("env") or {}).get("physics") or {})
    env_cls = (
        resolve("dc.envs.stub:StubTransportEnv")
        if args.stub
        else resolve((cfg.get("env") or {}).get("target", "dc.envs.transport:TransportEnv"))
    )

    print(f"device={device}  N={spec.n_agents}  K={spec.k_slots}  T={spec.episode_limit}")
    header = ("num_envs", "collect/s", "collect+learn/s", "updates/round", "s per 100k")
    print(f"{header[0]:>9} {header[1]:>12} {header[2]:>17} {header[3]:>14} {header[4]:>12}")

    for n in args.num_envs:
        env = env_cls(spec, num_envs=n, device=str(device), seed=0, **physics)
        trainer = Trainer(cfg, spec, env, device=device, run_root=args.run_root)
        steps_per_round = n * spec.episode_limit

        trainer.rollout(env, epsilon=1.0)  # warm up: first call pays import/alloc costs

        t0 = time.perf_counter()
        for _ in range(args.rounds):
            batch, _ = trainer.rollout(env, epsilon=1.0)
            trainer.buffer.add_batch(batch)
        collect_s = (time.perf_counter() - t0) / args.rounds

        batch_episodes = min(int(cfg["train"].get("batch_episodes", 32)), len(trainer.buffer))
        updates = trainer.updates_for(steps_per_round)
        t0 = time.perf_counter()
        for _ in range(updates):
            trainer.learn(trainer.buffer.sample(batch_episodes, device=device))
        learn_s = time.perf_counter() - t0

        collect_rate = steps_per_round / collect_s
        total_rate = steps_per_round / (collect_s + learn_s)
        print(
            f"{n:>9} {collect_rate:>12,.0f} {total_rate:>17,.0f} "
            f"{updates:>14,} {100_000 / total_rate:>12,.0f}"
        )

    print(
        f"\nreplay at {cfg['train'].get('buffer_episodes')} episodes: "
        f"{memory_estimate_mb(spec, int(cfg['train'].get('buffer_episodes', 1000))):,.0f} MB"
    )


if __name__ == "__main__":
    main()
