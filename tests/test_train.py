"""Tests for the agent, replay buffer, schedules, targets and the loop.

The ones worth reading are the correctness tests, not the shape tests:
Double-Q must have the online network choosing and the target evaluating, the
target must bootstrap through the time limit rather than zero it, masking must
hold, and the hidden state must restart at every unroll. Each of those is a bug
that trains quietly to the wrong answer instead of crashing.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from dc.contracts import BATCH_KEYS, ContractError, EnvSpec, validate_batch
from dc.train.config import deep_merge, load_config, spec_from_config
from dc.train.schedules import LinearSchedule

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)

SPEC = EnvSpec(n_agents=6, n_packages=2, obs_dim=14, state_dim=16, x_dim=7, episode_limit=8)


# -- schedules and config (no torch needed) ---------------------------------


def test_epsilon_anneals_over_the_first_half_then_holds():
    eps = LinearSchedule(start=1.0, end=0.05, anneal_frac=0.5)
    assert eps(0.0) == pytest.approx(1.0)
    assert eps(0.25) == pytest.approx(0.525)
    assert eps(0.5) == pytest.approx(0.05)
    assert eps(1.0) == pytest.approx(0.05)


def test_temperature_stays_flat_until_late_training():
    """Sharpening early saturates the softmax and kills the TD gradient into S."""
    temp = LinearSchedule(start=1.0, end=0.3, anneal_start_frac=0.8)
    assert temp(0.0) == pytest.approx(1.0)
    assert temp(0.79) == pytest.approx(1.0)
    assert temp(0.9) == pytest.approx(0.65)
    assert temp(1.0) == pytest.approx(0.3)


def test_schedules_reject_unknown_keys():
    from dc.train.schedules import schedules_from_config

    with pytest.raises(ContractError, match="unknown keys"):
        schedules_from_config({"epsilon": {"start": 1.0, "end": 0.0, "decay": 5}})


def test_config_layers_override_and_inherit():
    merged = deep_merge({"train": {"lr": 1.0, "gamma": 0.99}}, {"train": {"lr": 2.0}})
    assert merged["train"] == {"lr": 2.0, "gamma": 0.99}


def test_base_config_builds_a_spec_with_the_k_rule():
    cfg = load_config("configs/base.yaml")
    spec = spec_from_config(cfg)
    assert spec.n_agents == 12 and spec.k_slots == 6 and spec.n_slots == 7


# -- the stub environment ----------------------------------------------------


@needs_torch
def test_stub_env_emits_contract_shaped_rollouts():
    import torch

    from dc.envs.stub import StubTransportEnv

    env = StubTransportEnv(SPEC, num_envs=3, seed=0)
    data = env.reset()
    assert data["obs"].shape == (3, SPEC.n_agents, SPEC.obs_dim)
    assert data["gt_coalitions"].shape == (3, SPEC.n_agents)

    for _ in range(SPEC.episode_limit):
        data, r, d, info = env.step(torch.randint(0, SPEC.n_actions, (3, SPEC.n_agents)))
    assert float(d.max()) == 1.0, "the time limit must be the only done"
    with pytest.raises(RuntimeError):
        env.step(torch.zeros(3, SPEC.n_agents, dtype=torch.long))


@needs_torch
def test_stub_env_is_reproducible_from_its_own_generator():
    from dc.envs.stub import StubTransportEnv

    a = StubTransportEnv(SPEC, num_envs=2, seed=7).reset()["positions"]
    b = StubTransportEnv(SPEC, num_envs=2, seed=7).reset()["positions"]
    assert bool((a == b).all())


# -- the agent ---------------------------------------------------------------


@needs_torch
def test_agent_unrolls_a_sequence_and_returns_hidden_states():
    import torch

    from dc.agents.rnn_agent import RNNAgent

    agent = RNNAgent(SPEC, hidden_dim=16)
    q, h = agent(torch.randn(4, SPEC.episode_limit + 1, SPEC.n_agents, SPEC.obs_dim))
    assert q.shape == (4, SPEC.episode_limit + 1, SPEC.n_agents, SPEC.n_actions)
    assert h.shape == (4, SPEC.episode_limit + 1, SPEC.n_agents, 16)


@needs_torch
def test_agent_hidden_state_restarts_at_every_unroll():
    """Two identical replays must give identical utilities, with no carry-over."""
    import torch

    from dc.agents.rnn_agent import RNNAgent

    agent = RNNAgent(SPEC, hidden_dim=16)
    obs = torch.randn(2, 5, SPEC.n_agents, SPEC.obs_dim)
    assert torch.allclose(agent(obs)[0], agent(obs)[0])


@needs_torch
def test_agent_memory_actually_depends_on_history():
    import torch

    from dc.agents.rnn_agent import RNNAgent

    torch.manual_seed(0)
    agent = RNNAgent(SPEC, hidden_dim=16)
    obs = torch.randn(1, 4, SPEC.n_agents, SPEC.obs_dim)
    other = obs.clone()
    other[:, 0] += 5.0  # change only the FIRST step
    q_a, q_b = agent(obs)[0], agent(other)[0]
    assert not torch.allclose(q_a[:, -1], q_b[:, -1]), "the GRU should carry history forward"


@needs_torch
def test_agent_ids_break_symmetry_between_agents():
    import torch

    from dc.agents.rnn_agent import RNNAgent

    torch.manual_seed(0)
    same_obs = torch.randn(1, 1, 1, SPEC.obs_dim).expand(1, 1, SPEC.n_agents, SPEC.obs_dim)
    with_id = RNNAgent(SPEC, hidden_dim=16, use_agent_id=True)(same_obs)[0]
    without = RNNAgent(SPEC, hidden_dim=16, use_agent_id=False)(same_obs)[0]
    assert not torch.allclose(with_id[0, 0, 0], with_id[0, 0, 1])
    assert torch.allclose(without[0, 0, 0], without[0, 0, 1])


# -- replay ------------------------------------------------------------------


@needs_torch
def test_replay_round_trips_whole_episodes():
    from dc.envs.fake import FakeTransportEnv
    from dc.train.replay import EpisodeReplay

    batch = FakeTransportEnv(SPEC, seed=0).sample_batch(5, SPEC.episode_limit, ragged=False)
    buf = EpisodeReplay(SPEC, capacity=10)
    assert buf.add_batch(batch) == 5 and len(buf) == 5

    sample = buf.sample(3)
    assert set(sample) == set(BATCH_KEYS)
    assert validate_batch(sample, SPEC) == (3, SPEC.episode_limit)


@needs_torch
def test_replay_evicts_oldest_when_full_and_refuses_oversized_samples():
    from dc.envs.fake import FakeTransportEnv
    from dc.train.replay import EpisodeReplay

    env = FakeTransportEnv(SPEC, seed=1)
    buf = EpisodeReplay(SPEC, capacity=4)
    for _ in range(3):
        buf.add_batch(env.sample_batch(2, SPEC.episode_limit, ragged=False))
    assert len(buf) == 4  # 6 added, capacity 4
    with pytest.raises(ContractError, match="buffer holds"):
        buf.sample(5)


@needs_torch
def test_replay_rejects_a_malformed_rollout_at_the_door():
    from dc.envs.fake import FakeTransportEnv
    from dc.train.replay import EpisodeReplay

    batch = FakeTransportEnv(SPEC, seed=2).sample_batch(2, SPEC.episode_limit, ragged=False)
    batch["rewards"] = batch["rewards"][:, :-1]
    with pytest.raises(ContractError):
        EpisodeReplay(SPEC, capacity=4).add_batch(batch)


# -- the Double-Q target -----------------------------------------------------


@needs_torch
def test_double_q_uses_the_online_argmax_and_the_target_value():
    """The whole point of Double Q: one network chooses, the other evaluates."""
    import torch

    from dc.train.targets import double_q_target

    b, t, n = 1, 2, SPEC.n_agents
    q_online = torch.zeros(b, t + 1, n, SPEC.n_actions)
    q_target = torch.zeros(b, t + 1, n, SPEC.n_actions)
    q_online[..., 3] = 10.0     # the online net prefers action 3
    q_target[..., 3] = 1.0      # ... which the target says is worth 1.0
    q_target[..., 1] = 99.0     # the target's own favourite must be ignored

    class SumMixer:
        def __call__(self, values, *a, **kw):
            return values.sum(-1, keepdim=True), None, {}

    batch = {
        "rewards": torch.zeros(b, t, 1),
        "mask": torch.ones(b, t, 1),
        "agent_features": torch.zeros(b, t + 1, n, SPEC.x_dim),
        "state": torch.zeros(b, t + 1, SPEC.state_dim),
        "positions": torch.zeros(b, t + 1, n, 2),
        "gt_coalitions": torch.zeros(b, t + 1, n, dtype=torch.long),
        "avail_actions": torch.ones(b, t + 1, n, SPEC.n_actions),
    }
    y = double_q_target(
        q_online=q_online, q_target=q_target, target_mixer=SumMixer(), batch=batch,
        h_target=torch.zeros(b, t + 1, n, 4), gamma=1.0,
    )
    assert torch.allclose(y, torch.full((b, t, 1), float(n)))  # n agents x 1.0, not 99


@needs_torch
def test_target_bootstraps_through_the_time_limit():
    """A truncation is not a terminal state: the future value must survive."""
    import torch

    from dc.train.targets import double_q_target

    b, t, n = 1, 1, SPEC.n_agents

    class SumMixer:
        def __call__(self, values, *a, **kw):
            return values.sum(-1, keepdim=True), None, {}

    batch = {
        "rewards": torch.zeros(b, t, 1),
        "dones": torch.ones(b, t, 1),  # the episode ends here, by the clock
        "mask": torch.ones(b, t, 1),
        "agent_features": torch.zeros(b, t + 1, n, SPEC.x_dim),
        "state": torch.zeros(b, t + 1, SPEC.state_dim),
        "positions": torch.zeros(b, t + 1, n, 2),
        "gt_coalitions": torch.zeros(b, t + 1, n, dtype=torch.long),
        "avail_actions": torch.ones(b, t + 1, n, SPEC.n_actions),
    }
    y = double_q_target(
        q_online=torch.ones(b, t + 1, n, SPEC.n_actions),
        q_target=torch.ones(b, t + 1, n, SPEC.n_actions),
        target_mixer=SumMixer(), batch=batch,
        h_target=torch.zeros(b, t + 1, n, 4), gamma=0.99,
    )
    assert float(y[0, 0, 0]) == pytest.approx(0.99 * n), "done must not zero the bootstrap"


@needs_torch
def test_unavailable_actions_are_never_chosen_by_the_target():
    import torch

    from dc.train.targets import greedy_next_actions

    q = torch.zeros(1, 1, 2, 5)
    q[..., 4] = 10.0
    avail = torch.ones(1, 1, 2, 5)
    avail[..., 4] = 0
    assert int(greedy_next_actions(q, avail).max()) != 4


# -- the loop, end to end ----------------------------------------------------


@needs_torch
def _tiny_cfg(tmp_path, algo="configs/algo/qmix.yaml", episodes=2):
    cfg = load_config("configs/base.yaml", algo)
    cfg["env"] = {**cfg["env"], "n_agents": SPEC.n_agents, "n_packages": SPEC.n_packages,
                  "obs_dim": SPEC.obs_dim, "state_dim": SPEC.state_dim, "x_dim": SPEC.x_dim,
                  "episode_limit": SPEC.episode_limit}
    cfg["train"] = {**cfg["train"], "total_env_steps": 4 * SPEC.episode_limit,
                    "batch_episodes": 2, "buffer_episodes": 8}
    cfg["eval"] = {**cfg["eval"], "every_env_steps": SPEC.episode_limit, "episodes": episodes}
    cfg["agent"] = {"args": {"hidden_dim": 16}}
    return cfg


@needs_torch
@pytest.mark.parametrize("algo", ["configs/algo/qmix.yaml", "configs/algo/vdn.yaml"])
def test_a_short_run_produces_metrics_records_and_a_summary(tmp_path, algo):
    import csv

    from dc.envs.stub import StubTransportEnv
    from dc.train.loop import Trainer

    cfg = _tiny_cfg(tmp_path, algo)
    spec = spec_from_config(cfg)
    trainer = Trainer(
        cfg, spec,
        StubTransportEnv(spec, num_envs=2, seed=0),
        eval_env=StubTransportEnv(spec, num_envs=2, seed=1),
        run_root=str(tmp_path),
    )
    trainer.run()

    rows = list(csv.DictReader(open(trainer.logger.metrics_path)))
    assert rows, "the run wrote no metrics"
    assert rows[0]["algo"] == cfg["name"]
    assert rows[0]["ari_contact"] == "", "the trainer must leave Akhil's columns empty"
    assert float(rows[-1]["wall_clock_s"]) > 0
    assert (trainer.logger.run_dir / "summary.json").exists()

    dumps = list((trainer.logger.run_dir / "eval").glob("step_*/ep_*.npz"))
    assert len(dumps) >= cfg["eval"]["episodes"]


@needs_torch
def test_a_flat_method_dumps_minus_one_assignments(tmp_path):
    """QMIX has no memberships, so ARI and switch rate must stay uncomputable."""
    from dc.envs.stub import StubTransportEnv
    from dc.eval.evaluator import read_record
    from dc.train.loop import Trainer

    cfg = _tiny_cfg(tmp_path)
    spec = spec_from_config(cfg)
    trainer = Trainer(cfg, spec, StubTransportEnv(spec, num_envs=2, seed=0), run_root=str(tmp_path))
    trainer.evaluate()

    record = read_record(next((trainer.logger.run_dir / "eval").glob("step_*/ep_*.npz")))
    assert (np.asarray(record.assignments) == -1).all()
    assert np.asarray(record.gt_coalitions).shape == (spec.episode_limit, spec.n_agents)


@needs_torch
def test_learning_reduces_the_td_loss_on_a_fixed_batch(tmp_path):
    """A sanity check that gradients actually reach the agent and the mixer."""
    from dc.envs.stub import StubTransportEnv
    from dc.train.loop import Trainer

    cfg = _tiny_cfg(tmp_path)
    cfg["train"]["lr"] = 0.01
    spec = spec_from_config(cfg)
    trainer = Trainer(cfg, spec, StubTransportEnv(spec, num_envs=4, seed=0), run_root=str(tmp_path))

    batch, _ = trainer.rollout(trainer.env, epsilon=1.0)
    trainer.buffer.add_batch(batch)
    sample = trainer.buffer.sample(4)
    first = trainer.learn(sample)["td_loss"]
    for _ in range(30):
        last = trainer.learn(sample)["td_loss"]
    assert last < first, f"td loss did not fall: {first:.4f} -> {last:.4f}"


@needs_torch
def test_target_networks_track_the_online_ones_slowly(tmp_path):
    import torch

    from dc.envs.stub import StubTransportEnv
    from dc.train.loop import Trainer

    cfg = _tiny_cfg(tmp_path)
    spec = spec_from_config(cfg)
    trainer = Trainer(cfg, spec, StubTransportEnv(spec, num_envs=2, seed=0), run_root=str(tmp_path))

    before = [p.clone() for p in trainer.target_agent.parameters()]
    with torch.no_grad():  # shove the online weights somewhere far away
        for p in trainer.agent.parameters():
            p.add_(10.0)
    trainer._polyak()
    moved = [
        float((a - b).abs().max()) for a, b in zip(trainer.target_agent.parameters(), before)
    ]
    tau = cfg["train"]["target_tau"]
    assert all(m == pytest.approx(10.0 * tau, abs=1e-4) for m in moved)


# -- checkpointing -----------------------------------------------------------


@needs_torch
def test_a_run_can_be_stopped_and_resumed(tmp_path):
    """Pause/resume must restore weights, optimizer state and the step counter."""
    import torch

    from dc.envs.stub import StubTransportEnv
    from dc.train.loop import Trainer

    cfg = _tiny_cfg(tmp_path)
    spec = spec_from_config(cfg)

    def make():
        return Trainer(cfg, spec, StubTransportEnv(spec, num_envs=2, seed=0), run_root=str(tmp_path))

    first = make()
    batch, _ = first.rollout(first.env, epsilon=1.0)
    first.buffer.add_batch(batch)
    for _ in range(3):
        first.learn(first.buffer.sample(2))
    first.env_step = 4242
    path = first.save_checkpoint()
    assert path.exists()

    second = make()
    assert not torch.allclose(  # a fresh trainer starts somewhere else
        next(iter(second.agent.parameters())), next(iter(first.agent.parameters()))
    )
    assert second.resume() is True
    assert second.env_step == 4242
    for a, b in zip(first.agent.parameters(), second.agent.parameters()):
        assert torch.allclose(a, b)
    for a, b in zip(first.target_mixer.parameters(), second.target_mixer.parameters()):
        assert torch.allclose(a, b)
    assert second.clock.seconds >= 0.0


@needs_torch
def test_resume_is_a_no_op_without_a_checkpoint(tmp_path):
    from dc.envs.stub import StubTransportEnv
    from dc.train.loop import Trainer

    cfg = _tiny_cfg(tmp_path)
    spec = spec_from_config(cfg)
    trainer = Trainer(cfg, spec, StubTransportEnv(spec, num_envs=2, seed=0), run_root=str(tmp_path))
    assert trainer.resume() is False and trainer.env_step == 0


@needs_torch
def test_a_resumed_run_continues_the_metrics_file(tmp_path):
    import csv

    from dc.envs.stub import StubTransportEnv
    from dc.train.loop import Trainer

    cfg = _tiny_cfg(tmp_path)
    spec = spec_from_config(cfg)
    env = lambda: StubTransportEnv(spec, num_envs=2, seed=0)  # noqa: E731

    first = Trainer(cfg, spec, env(), run_root=str(tmp_path))
    first.run()
    rows_before = len(list(csv.DictReader(open(first.logger.metrics_path))))
    assert first.checkpoint_path.exists(), "a finished run must leave a checkpoint"

    second = Trainer(cfg, spec, env(), run_root=str(tmp_path))
    assert second.resume() and second.env_step == first.env_step
    second.run(total_env_steps=first.env_step + 2 * spec.episode_limit)

    rows_after = len(list(csv.DictReader(open(second.logger.metrics_path))))
    assert rows_after > rows_before, "resumed run should append, not truncate"


# -- TD(lambda) --------------------------------------------------------------


@needs_torch
def test_lambda_zero_is_exactly_the_one_step_target():
    import torch

    from dc.train.targets import lambda_returns

    b, t = 2, 6
    r = torch.randn(b, t, 1)
    q_next = torch.randn(b, t, 1)
    mask = torch.ones(b, t, 1)
    got = lambda_returns(r, q_next, mask, gamma=0.99, td_lambda=0.0)
    assert torch.allclose(got, r + 0.99 * q_next, atol=1e-6)


@needs_torch
def test_lambda_one_is_the_monte_carlo_return():
    """With lambda = 1 nothing bootstraps except the final step."""
    import torch

    from dc.train.targets import lambda_returns

    b, t, gamma = 1, 4, 0.9
    r = torch.ones(b, t, 1)
    q_next = torch.zeros(b, t, 1)
    q_next[:, -1] = 5.0  # only the final bootstrap should survive
    got = lambda_returns(r, q_next, torch.ones(b, t, 1), gamma=gamma, td_lambda=1.0)

    expected = []
    for start in range(t):
        acc, discount = 0.0, 1.0
        for k in range(start, t):
            acc += discount * 1.0
            discount *= gamma
        acc += discount * 5.0  # the terminal bootstrap, discounted to `start`
        expected.append(acc)
    assert torch.allclose(got.squeeze(), torch.tensor(expected), atol=1e-5)


@needs_torch
def test_lambda_returns_stop_at_a_padded_step():
    """A step whose successor is padding must bootstrap, not read garbage."""
    import torch

    from dc.train.targets import lambda_returns

    b, t = 1, 4
    r = torch.zeros(b, t, 1)
    r[:, 1] = 1.0
    q_next = torch.full((b, t, 1), 3.0)
    mask = torch.ones(b, t, 1)
    mask[:, 2:] = 0.0  # episode really ends after index 1
    got = lambda_returns(r, q_next, mask, gamma=1.0, td_lambda=1.0)
    assert float(got[0, 1]) == pytest.approx(1.0 + 3.0)
    assert float(got[0, 0]) == pytest.approx(0.0 + 4.0)


@needs_torch
def test_td_lambda_propagates_a_late_reward_further_than_one_step():
    """The whole point: distant credit arrives in one update, not T of them."""
    import torch

    from dc.train.targets import lambda_returns

    b, t = 1, 10
    r = torch.zeros(b, t, 1)
    r[:, -1] = 1.0  # a single reward at the very end
    q_next = torch.zeros(b, t, 1)
    mask = torch.ones(b, t, 1)

    one_step = lambda_returns(r, q_next, mask, gamma=0.99, td_lambda=0.0)
    lam = lambda_returns(r, q_next, mask, gamma=0.99, td_lambda=0.8)
    assert float(one_step[0, 0]) == pytest.approx(0.0)       # nothing reaches step 0
    assert float(lam[0, 0]) > 0.05                            # TD(lambda) does


@needs_torch
def test_curriculum_touches_the_training_env_only(tmp_path):
    """Eval must always see the full arena, or returns are not comparable."""
    from dc.envs.stub import StubTransportEnv
    from dc.train.loop import Trainer

    class Recording(StubTransportEnv):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.radii = []

        def set_package_spawn_radius(self, r):
            self.radii.append(r)

    cfg = _tiny_cfg(tmp_path)
    cfg["train"] = {**cfg["train"], "curriculum_radius": 0.6, "curriculum_until_frac": 0.5}
    spec = spec_from_config(cfg)
    train_env, eval_env = Recording(spec, num_envs=2, seed=0), Recording(spec, num_envs=2, seed=1)

    trainer = Trainer(cfg, spec, train_env, eval_env=eval_env, run_root=str(tmp_path))
    trainer.run()

    assert train_env.radii, "the curriculum never reached the training env"
    assert train_env.radii[0] == 0.6, "should start inside the ring"
    assert train_env.radii[-1] is None, "should open out to the full arena later"
    assert eval_env.radii == [], "the evaluation env must never be given a curriculum"
