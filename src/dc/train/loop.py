"""The training loop: collect, store, learn, evaluate.

One loop for every method in the ladder. Which mixer runs, and whether it has a
membership provider, comes from the config's dotted paths -- there is no
``if algo == ...`` anywhere in this file, so adding a method never means
editing it (work_division.md).

The order of a round is: collect whole episodes with epsilon-greedy actions,
push them into the replay buffer, take a learner step on a sampled batch, then
soft-update the target networks. Evaluation runs on its own environment with
epsilon = 0 and dumps one ``EvalRecord`` per episode for the offline evaluator.

Three things here are easy to get wrong and are called out in
``Architecture.md`` Section 11: hidden states are re-initialised for both the
online and the target agent at the start of every unroll; the target is built
with the online network choosing and the target network evaluating; and every
loss average is masked.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from dc.contracts import OBS_KEYS, ContractError, EnvSpec, EvalRecord, resolve
from dc.eval.evaluator import write_record
from dc.losses.structure import structure_losses
from dc.train.config import build_component
from dc.train.logging import RunLogger, TrainClock, run_id_for  # noqa: F401  (TrainClock: resume)
from dc.train.replay import EpisodeReplay
from dc.train.schedules import schedules_from_config
from dc.train.targets import double_q_target

__all__ = ["Trainer"]


class Trainer:
    def __init__(
        self,
        cfg: dict,
        spec: EnvSpec,
        env: Any,
        *,
        eval_env: Any | None = None,
        device: torch.device | str = "cpu",
        run_root: str = "experiments",
    ) -> None:
        from dc.agents.rnn_agent import RNNAgent

        self.cfg, self.spec, self.env, self.eval_env = cfg, spec, env, eval_env
        self.device = torch.device(device)
        self.algo = str(cfg.get("name", "unnamed"))
        self.seed = int(cfg.get("seed", 0))
        self.train_cfg = cfg.get("train") or {}
        self.eval_cfg = cfg.get("eval") or {}
        self.loss_cfg = cfg.get("losses") or {}
        self._grad_gnn_td: float | None = None
        self._learn_steps = 0
        self._curriculum_now: float | None = -1.0  # forces the first apply

        self.agent = RNNAgent(spec, **(cfg.get("agent", {}).get("args") or {})).to(self.device)

        # A membership provider, when the config names one, is injected into the
        # mixer. Controls are parameter-free; the learned graph net is not.
        provider = build_component(cfg.get("membership"))
        extra: dict[str, Any] = {"membership": provider} if provider is not None else {}

        # The mixer's w-head and graph net consume agent hidden states, so their
        # width must match the agent's. Wire it rather than trusting two defaults
        # to stay equal: a mismatch surfaces as a shape error inside the mixer.
        mixer_entry = cfg.get("mixer") or {}
        if mixer_entry.get("target"):
            from inspect import signature

            target = resolve(mixer_entry["target"])
            try:
                accepts = signature(target).parameters
            except (TypeError, ValueError):  # pragma: no cover - builtins etc.
                accepts = {}
            if "agent_hidden_dim" in accepts and "agent_hidden_dim" not in (mixer_entry.get("args") or {}):
                extra["agent_hidden_dim"] = self.agent.hidden_dim
        self.mixer = build_component(cfg.get("mixer"), spec, **extra)
        if self.mixer is None:
            raise ContractError("config has no 'mixer' entry")
        self.mixer = self.mixer.to(self.device)

        self.target_agent = copy.deepcopy(self.agent).requires_grad_(False)
        self.target_mixer = copy.deepcopy(self.mixer).requires_grad_(False)

        params = list(self.agent.parameters()) + list(self.mixer.parameters())
        self.opt = torch.optim.Adam(params, lr=float(self.train_cfg.get("lr", 5e-4)))

        self.buffer = EpisodeReplay(
            spec, capacity=int(self.train_cfg.get("buffer_episodes", 1000)), seed=self.seed
        )
        self.schedules = schedules_from_config(cfg.get("schedules") or {})
        self.clock = TrainClock()
        self.logger = RunLogger(run_root, run_id_for(self.algo, spec.n_agents, self.seed), cfg)
        self.env_step = 0

    # -- acting ----------------------------------------------------------

    def _select_actions(self, q: torch.Tensor, avail: torch.Tensor, epsilon: float) -> torch.Tensor:
        """Epsilon-greedy over available actions. ``q`` and ``avail`` are ``(E, N, A)``."""
        q = q.masked_fill(avail <= 0, float("-inf"))
        greedy = q.argmax(dim=-1)
        if epsilon <= 0.0:
            return greedy
        random = torch.multinomial((avail > 0).float().reshape(-1, q.shape[-1]), 1).view(greedy.shape)
        explore = torch.rand(greedy.shape, device=q.device) < epsilon
        return torch.where(explore, random, greedy)

    @torch.no_grad()
    def rollout(self, env: Any, epsilon: float) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """One synchronous round of whole episodes. Returns a contract batch."""
        data = env.reset()
        h = self.agent.init_hidden(env.num_envs, self.device)

        obs_like = {k: [data[k]] for k in OBS_KEYS}
        actions, rewards, dones = [], [], []
        # Per episode, not pooled: each env runs its own episode, so a record
        # must carry only its own deliveries.
        deliveries: list[list[list[int]]] = [[] for _ in range(env.num_envs)]
        delivered_total = torch.zeros(env.num_envs, device=self.device)

        for t in range(self.spec.episode_limit):
            q, h = self.agent.step(data["obs"], h)
            a = self._select_actions(q, data["avail_actions"], epsilon)
            data, reward, done, info = env.step(a)

            actions.append(a[..., None])
            rewards.append(reward)
            dones.append(done)
            for key in obs_like:
                obs_like[key].append(data[key])

            delivered_total = info.get("delivered_total", delivered_total)
            # delivered_mask is (E, M) and names WHICH package was delivered, which
            # the regroup-after-delivery criterion needs (akhil.md q7). Fall back
            # to the count if an env only reports delivered_now.
            mask_now = info.get("delivered_mask")
            if mask_now is not None and bool(mask_now.any()):
                for env_i, pkg in mask_now.nonzero(as_tuple=False).tolist():
                    deliveries[env_i].append([t, int(pkg)])
            elif mask_now is None:
                now = info.get("delivered_now")
                if now is not None:
                    for env_i in (now > 0).nonzero(as_tuple=False).flatten().tolist():
                        deliveries[env_i].append([t, -1])  # -1: package identity unknown

        batch = {k: torch.stack(v, dim=1) for k, v in obs_like.items()}
        batch["actions"] = torch.stack(actions, dim=1)
        batch["rewards"] = torch.stack(rewards, dim=1)
        batch["dones"] = torch.stack(dones, dim=1)
        batch["mask"] = torch.ones_like(batch["rewards"])
        return batch, {"delivered_total": delivered_total, "deliveries": deliveries}

    # -- learning ---------------------------------------------------------

    def _progress(self) -> float:
        total = self.train_cfg.get("total_env_steps") or 1
        return self.env_step / float(total)

    def learn(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        temperature = self._schedule("temperature", 1.0)

        q_online, h_online = self.agent(batch["obs"])
        q_sel = q_online[:, :-1].gather(-1, batch["actions"]).squeeze(-1)

        with torch.no_grad():
            q_target, h_target = self.target_agent(batch["obs"])

        y = double_q_target(
            q_online=q_online,
            q_target=q_target,
            target_mixer=self.target_mixer,
            batch=batch,
            h_target=h_target,
            gamma=float(self.train_cfg.get("gamma", 0.99)),
            temperature=temperature,
            td_lambda=float(self.train_cfg.get("td_lambda", 0.0)),
        )

        q_tot, S, aux = self.mixer(
            q_sel,
            h_online[:, :-1],
            batch["agent_features"][:, :-1],
            batch["state"][:, :-1],
            batch["positions"][:, :-1],
            gt=batch["gt_coalitions"][:, :-1],
            mask=batch["mask"],
            temperature=temperature,
        )

        mask = batch["mask"]
        td_loss = (((q_tot - y) ** 2) * mask).sum() / mask.sum()
        loss = td_loss

        # The structure losses always use the UN-detached S. The detach flag
        # blocks the TD gradient into the membership network; if these were
        # detached too, the ablation's graph net would never train at all.
        structure: dict[str, Any] = {}
        if S is not None and aux.get("W") is not None and self.loss_cfg:
            betas = {
                "cut": float(self.loss_cfg.get("beta_cut", 0.0)),
                "cap": float(self.loss_cfg.get("beta_cap", 0.0)),
                "sharp": self._schedule("beta_sharp", float(self.loss_cfg.get("beta_sharp", 0.0))),
                "temp": float(self.loss_cfg.get("beta_temp", 0.0)),
                "bg": float(self.loss_cfg.get("beta_bg", 0.0)),
            }
            structure = structure_losses(
                S, aux["W"], mask, cap=float(self.loss_cfg.get("cap", 4.0)), betas=betas
            )
            loss = loss + structure["total"]

        # ||grad_GNN L_TD||: the saturation alarm. If this collapses while the
        # mean max membership goes to 1, the softmax has saturated and the full
        # method has silently become the ablation (Architecture.md Section 7).
        self._maybe_measure_gnn_gradient(td_loss)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(
            list(self.agent.parameters()) + list(self.mixer.parameters()),
            float(self.train_cfg.get("grad_clip", 10.0)),
        )
        self.opt.step()
        self._polyak()

        stats = {"td_loss": float(td_loss.detach()), "grad_norm": float(grad_norm)}
        stats.update({f"loss_{k}": float(v.detach()) for k, v in structure.items()})
        if self._grad_gnn_td is not None:
            stats["grad_gnn_td"] = self._grad_gnn_td
        if S is not None:
            stats["mean_max_membership"] = float(S.max(dim=-1).values.mean())
            stats["k_eff"] = float((S[..., 1:].sum(dim=2) > 1e-3).float().sum(dim=-1).mean())
        return stats

    def _maybe_measure_gnn_gradient(self, td_loss: torch.Tensor) -> None:
        """Measure ||grad of L_TD at the membership network||, every Nth update.

        It needs a second partial backward pass, so it is sampled rather than
        computed every step. It stays None for methods whose memberships are
        fixed (every control) or detached, where it is identically zero by
        construction and the unit tests already pin that.
        """
        self._learn_steps += 1
        every = int(self.train_cfg.get("diagnostics_every", 10))
        membership = getattr(self.mixer, "membership", None)
        if membership is None or getattr(self.mixer, "detach", False):
            return
        if self._learn_steps % every:
            return
        # Every control is a plain object with no parameters at all, not an
        # nn.Module, so ask before assuming (akhil.md 6.1).
        get_params = getattr(membership, "parameters", None)
        if get_params is None:
            return
        params = [p for p in get_params() if p.requires_grad]
        if not params:
            return
        grads = torch.autograd.grad(td_loss, params, retain_graph=True, allow_unused=True)
        total = sum(float(g.pow(2).sum()) for g in grads if g is not None)
        self._grad_gnn_td = total**0.5

    def _apply_curriculum(self) -> None:
        """Shrink the package spawn ring early in training, then turn it off.

        Akhil's `set_package_spawn_radius` is runtime-only by design so the
        evaluation env cannot inherit it from a yaml: eval must always use the
        full arena or its returns are not comparable across methods. So this
        touches ``self.env`` and never ``self.eval_env``.
        """
        radius = self.train_cfg.get("curriculum_radius")
        if radius is None or not hasattr(self.env, "set_package_spawn_radius"):
            return
        until = float(self.train_cfg.get("curriculum_until_frac", 0.5))
        want = float(radius) if self._progress() < until else None
        if want != self._curriculum_now:
            self.env.set_package_spawn_radius(want)
            self._curriculum_now = want

    def updates_for(self, env_steps_collected: int) -> int:
        """How many gradient steps to take after collecting ``env_steps_collected``.

        Expressed as a rate per 1000 env steps rather than "once per round", so
        the update-to-data ratio does not silently change with ``num_envs``. At
        128 parallel envs a round is 25,600 env steps: one update per round
        would be ~20 gradient steps in a 500k-step run, and nothing would learn.
        """
        rate = float(self.train_cfg.get("updates_per_1k_steps", 4.0))
        return max(1, int(round(env_steps_collected / 1000.0 * rate)))

    def _schedule(self, name: str, default: float) -> float:
        sched = self.schedules.get(name)
        return default if sched is None else sched(self._progress())

    def _polyak(self) -> None:
        """theta_target <- tau * theta + (1 - tau) * theta_target, same rule for every method."""
        tau = float(self.train_cfg.get("target_tau", 0.005))
        with torch.no_grad():
            for online, target in ((self.agent, self.target_agent), (self.mixer, self.target_mixer)):
                for p, p_t in zip(online.parameters(), target.parameters()):
                    p_t.mul_(1.0 - tau).add_(tau * p.detach())

    # -- evaluation --------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict[str, Any]:
        """Greedy rollout, dumped records, one metrics.csv row."""
        env = self.eval_env or self.env
        batch, extras = self.rollout(env, epsilon=0.0)

        q_online, h_online = self.agent(batch["obs"])
        q_sel = q_online[:, :-1].gather(-1, batch["actions"]).squeeze(-1)
        _, S, _ = self.mixer(
            q_sel,
            h_online[:, :-1],
            batch["agent_features"][:, :-1],
            batch["state"][:, :-1],
            batch["positions"][:, :-1],
            gt=batch["gt_coalitions"][:, :-1],
            mask=batch["mask"],
            temperature=self._schedule("temperature", 1.0),
        )

        returns = batch["rewards"].squeeze(-1).sum(dim=1)
        gt = batch["gt_coalitions"][:, :-1]
        n_eps = int(returns.shape[0])
        # -1 means "this method has no memberships", which leaves the ARI and
        # switch-rate cells empty instead of a misleading zero (akhil.md q5).
        assignments = (
            torch.full(gt.shape, -1, dtype=torch.long)
            if S is None
            else S.argmax(dim=-1).to("cpu")
        )

        if self.eval_cfg.get("dump_records", True):
            for i in range(n_eps):
                write_record(
                    EvalRecord(
                        run_id=self.logger.run_id,
                        algo=self.algo,
                        n_agents=self.spec.n_agents,
                        seed=self.seed,
                        env_step=self.env_step,
                        episode_idx=i,
                        episode_return=float(returns[i]),
                        packages_delivered=int(extras["delivered_total"][i]),
                        assignments=assignments[i].numpy(),
                        gt_coalitions=gt[i].to("cpu").numpy(),
                        in_contact=(gt[i] > 0).to("cpu").numpy(),
                        meta={"deliveries": extras["deliveries"][i]},
                    ),
                    self.logger.run_dir,
                )

        row: dict[str, Any] = {
            "algo": self.algo,
            "n_agents": self.spec.n_agents,
            "seed": self.seed,
            "env_step": self.env_step,
            "wall_clock_s": round(self.clock.seconds, 3),
            "return_mean": float(returns.mean()),
            "return_std": float(returns.std(unbiased=True)) if n_eps > 1 else 0.0,
            "packages_delivered": float(extras["delivered_total"].mean()),
        }
        if S is not None:
            row["mean_max_membership"] = float(S.max(dim=-1).values.mean())
            row["k_eff"] = float((S[..., 1:].sum(dim=2) > 1e-3).float().sum(dim=-1).mean())
        if self._grad_gnn_td is not None:
            row["grad_gnn_td"] = self._grad_gnn_td
        return self.logger.log(**row)

    # -- checkpointing -----------------------------------------------------

    @property
    def checkpoint_path(self):
        return self.logger.run_dir / "checkpoints" / "latest.pt"

    def state_dict(self) -> dict[str, Any]:
        return {
            "env_step": self.env_step,
            "agent": self.agent.state_dict(),
            "mixer": self.mixer.state_dict(),
            "target_agent": self.target_agent.state_dict(),
            "target_mixer": self.target_mixer.state_dict(),
            "optimizer": self.opt.state_dict(),
            "clock_seconds": self.clock.seconds,
            "torch_rng": torch.get_rng_state(),
            "buffer_rng": self.buffer._rng.bit_generator.state,
        }

    def save_checkpoint(self):
        """Write ``checkpoints/latest.pt``, atomically.

        Called at every evaluation. A 2-hour run that dies at 1h59m with no
        checkpoint is two hours gone, and the full grid is ~33 machine-hours,
        so this is insurance rather than a convenience. It also makes a run
        pausable: stop it whenever, resume where it left off.

        The replay buffer is deliberately NOT saved -- it is ~380 MB at N=12,
        which would dominate the checkpoint. On resume the buffer refills from
        fresh collection, so a resumed run sees a briefly smaller buffer than
        an uninterrupted one. That is the one way resume is not bit-identical.
        """
        path = self.checkpoint_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)  # atomic: a crash mid-write cannot corrupt latest.pt
        return path

    def resume(self) -> bool:
        """Load ``checkpoints/latest.pt`` if present. Returns whether it did."""
        path = self.checkpoint_path
        if not path.exists():
            return False
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.agent.load_state_dict(state["agent"])
        self.mixer.load_state_dict(state["mixer"])
        self.target_agent.load_state_dict(state["target_agent"])
        self.target_mixer.load_state_dict(state["target_mixer"])
        self.opt.load_state_dict(state["optimizer"])
        self.env_step = int(state["env_step"])
        self.clock = TrainClock(initial=float(state.get("clock_seconds", 0.0)))
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"].cpu().to(torch.uint8))
        if "buffer_rng" in state:
            self.buffer._rng.bit_generator.state = state["buffer_rng"]
        return True

    # -- the loop ----------------------------------------------------------

    def run(self, total_env_steps: int | None = None) -> dict[str, Any]:
        total = int(total_env_steps or self.train_cfg.get("total_env_steps") or 0)
        if total <= 0:
            raise ContractError("train.total_env_steps must be set (the throughput benchmark sizes it)")

        every = int(self.eval_cfg.get("every_env_steps", 10_000))
        batch_episodes = int(self.train_cfg.get("batch_episodes", 32))
        next_eval, last_stats = self.env_step, {}  # self.env_step is non-zero when resuming

        while self.env_step < total:
            with self.clock:  # collection and learning are billed; evaluation is not
                self._apply_curriculum()
                epsilon = self._schedule("epsilon", 0.05)
                batch, _ = self.rollout(self.env, epsilon)
                self.buffer.add_batch(batch)
                collected = int(batch["mask"].shape[0]) * self.spec.episode_limit
                self.env_step += collected

                for _ in range(self.updates_for(collected)):
                    if len(self.buffer) < batch_episodes:
                        break
                    last_stats = self.learn(self.buffer.sample(batch_episodes, device=self.device))

            if self.env_step >= next_eval:
                self.evaluate()
                self.save_checkpoint()
                next_eval += every

        self.logger.write_summary(
            algo=self.algo, seed=self.seed, n_agents=self.spec.n_agents,
            env_steps=self.env_step, train_seconds=round(self.clock.seconds, 3), **last_stats,
        )
        return last_stats
