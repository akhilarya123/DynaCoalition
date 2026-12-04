#!/usr/bin/env python
"""Run one training run.

    python scripts/train.py --algo configs/algo/qmix.yaml \
                            --env configs/env/transport_n12.yaml \
                            --seed 0 --total-env-steps 500000

    python scripts/train.py --algo configs/algo/qmix.yaml --stub \
                            --total-env-steps 4000        # no VMAS needed

One run = one seed, from scratch (EXPERIMENT_PLAN.md Section 4). Results land
in ``<run-root>/<algo>_n<N>_s<seed>/``: ``config.yaml``, ``metrics.csv``,
``summary.json`` and the dumped eval records. Afterwards::

    python -m dc.eval.evaluator <run-root>/<run_id>

fills in the ARI and switch-rate columns.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dc.contracts import resolve
from dc.seeding import set_seed
from dc.train.config import load_config, spec_from_config
from dc.train.loop import Trainer

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default=str(REPO / "configs/base.yaml"))
    p.add_argument("--env", default=None, help="configs/env/*.yaml (omit with --stub)")
    p.add_argument("--algo", required=True, help="configs/algo/*.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-env-steps", type=int, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--run-root", default=None)
    p.add_argument("--stub", action="store_true", help="use the steppable stub env, not VMAS")
    p.add_argument("--eval-every", type=int, default=None, help="env steps between evaluations")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any config key by dotted path, e.g. --set train.td_lambda=0.6",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue from the run's latest checkpoint instead of starting over",
    )
    args = p.parse_args()

    cfg = load_config(args.base, args.env, args.algo)
    if args.total_env_steps is not None:
        cfg.setdefault("train", {})["total_env_steps"] = args.total_env_steps
    if args.num_envs is not None:
        cfg.setdefault("train", {})["num_envs"] = args.num_envs
    if args.eval_every is not None:
        cfg.setdefault("eval", {})["every_env_steps"] = args.eval_every
    for override in args.set:
        key, _, raw = override.partition("=")
        if not raw:
            raise SystemExit(f"--set needs KEY=VALUE, got {override!r}")
        import yaml

        *path, leaf = key.split(".")
        node = cfg
        for part in path:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(raw)
    cfg["seed"] = args.seed

    set_seed(args.seed)
    spec = spec_from_config(cfg)

    from dc.device import get_device

    device = get_device(args.device or cfg.get("device", "auto"))
    num_envs = int(cfg.get("train", {}).get("num_envs", 32))
    physics = dict((cfg.get("env") or {}).get("physics") or {})

    if args.stub:
        from dc.envs.stub import StubTransportEnv as EnvClass

        physics = {}
    else:
        EnvClass = resolve((cfg.get("env") or {}).get("target", "dc.envs.transport:TransportEnv"))

    env = EnvClass(spec, num_envs=num_envs, device=str(device), seed=args.seed, **physics)
    eval_env = EnvClass(
        spec,
        num_envs=int(cfg.get("eval", {}).get("episodes", 16)),
        device=str(device),
        seed=args.seed + 10_000,  # eval episodes are not the training episodes
        **physics,
    )

    run_root = args.run_root or cfg.get("run_dir", "experiments")
    trainer = Trainer(cfg, spec, env, eval_env=eval_env, device=device, run_root=run_root)
    print(f"[dc] {trainer.logger.run_id} -> {trainer.logger.run_dir}  (device={device}, envs={num_envs})")
    if args.resume:
        if trainer.resume():
            print(f"[dc] resumed from {trainer.checkpoint_path} at {trainer.env_step:,} env steps")
        else:
            print(f"[dc] no checkpoint at {trainer.checkpoint_path}; starting from scratch")
    trainer.run()
    print(f"[dc] done: {trainer.env_step} env steps in {trainer.clock.seconds:.1f}s of training")


if __name__ == "__main__":
    main()
