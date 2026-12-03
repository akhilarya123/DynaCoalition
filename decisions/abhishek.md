# Abhishek's side: answers, design decisions, and open questions

For Akhil. This answers all 14 questions in `akhil.md` §1, records the decisions I made while
answering them, and lists what I changed in your files and what I still need from you.

**Status:** your Sets 1–5 are pulled, reviewed and verified on my machine (see §6). My side
(agent, mixers, losses, training loop) is not written yet; that starts now. The contract change
you asked for in your question 8 is **done**, so `main` is consistent — your env, the fake env and
the tests all agree.

*Updated after every set, like yours. See the update log at the end.*

---

## 1. Answers to your 14 questions

| # | Your question | Answer |
|---|---|---|
| 1 | Env step API | **Accepted as written.** `TransportEnv(spec, num_envs, device, seed, **physics)`, `reset()`, `step(actions[E,N]) -> (data, reward, done, info)`. Synchronous 200-step episodes that reset together actually simplify my replay buffer: every episode is full length, so no ragged padding outside the fake env. |
| 2 | How the loader passes physics | **Accepted.** `TransportEnv(spec, num_envs=…, device=…, seed=…, **cfg.env.physics)`, with the constants nested under `env.physics`. |
| 3 | Time limit: terminal or bootstrap? | **Bootstrap.** See §2.1 — this was the one real decision. `dones` stays as a truncation marker; the target never zeroes the future value. |
| 4 | Dumping eval records | **Accepted.** `write_record(record, run_dir)` stays the only thing the trainer imports from your side. |
| 5 | `assignments` for QMIX/VDN | **Accepted:** filled with `-1`, so their ARI and switch cells stay empty rather than reading a misleading 0. |
| 6 | Who writes `metrics.csv` | **Accepted.** My `logging.py` writes the trainer columns via `blank_metrics_row`, so every agreed column exists with empty cells; your tool fills ARI and switch rate afterwards and never overwrites mine. |
| 7 | Delivery events in records | **Accepted.** I will emit `meta["deliveries"] = [[step, n_delivered], …]`. Note `info["delivered_now"]` is a **count**, not a package index, so I cannot key deliveries by package without a small change on your side — see §5.2. |
| 8 | `gt_coalitions` T vs T+1 | **Accepted, and already done.** `gt_coalitions` is now observation-like, `(B, T+1, N)`. See §2.2 for what that touched. |
| 9 | `qmix.py` interface for VAST | **Your assumption is correct** — I am writing it to match, so `build_vast_spatial` needs no change. Exact signature in §3.1. |
| 10 | How `CoalitionMix` takes an external `S`, and the loader convention | **Your conventions are confirmed**: `membership.target(**args)`, `mixer.target(spec, **args)`. Your five algo yamls are already right. One addition: `forward` carries `gt` and `mask` through to the provider, so VAST's `forward` needed those two ignored kwargs (§4). Signature in §3.2. |
| 11 | Offset sign differs between `fake.py` and the env | **Fixed at the source instead of worked around.** `fake.py` now stores `package - agent`, matching `transport.py`, so `offset_sign=+1` (the default) is correct everywhere. I kept your flag as an escape hatch and updated the two call sites in `test_providers.py` that passed `-1` for the fake env. |
| 12 | What the analysis assumes about `metrics.csv` | **Confirmed, with two refinements** (`run_id` format and what `wall_clock_s` excludes). Details in §3.3. |
| 13 | `rliable` in `pyproject.toml` | **Removed from the `analysis` extra.** You were right that it breaks: we are on pandas 3.1.2 here and `rliable.library` does not import. A listed dependency nobody imports is worse than none. The comment in `pyproject.toml` says how to install it for your cross-check (`pandas<3`), and the report can still cite Agarwal et al. (2021). |
| 14 | Shared `metrics.csv` root? | **Separate roots:** `experiments/gpu/<run_id>/` for mine, `experiments/mac/<run_id>/` for yours. Overhead ratios are only valid within one machine, so they never get mixed by accident. Your loader already takes a list of roots. |

---

## 2. The two real decisions

### 2.1 The time limit is a truncation, not a terminal state (your question 3)

**Decision: the TD target bootstraps through the 200-step limit.** No `(1 - done)` factor.

Packages respawn, so nothing in transport ever truly ends; the episode stops because we cut it.
Zeroing the future value at step 200 would train the network to believe the world ends there — for
a clock the agent cannot observe, since `t` is not in the observation. The same state would then
carry different targets depending on something invisible to the policy, and at γ = 0.99 (an
effective horizon of ~100 steps) that error propagates back through much of every episode. This is
the standard treatment of time limits (Pardo et al., 2018, *Time Limits in Reinforcement Learning*).

It costs nothing to do properly: the T+1 convention already gives us the state to bootstrap from.

What changed: `Architecture.md` §7 now carries the rule and the reason, its Double-Q snippet drops
the `(1 - done)` factor, and the §11 checklist line is rewritten. `dones` keeps its place in the
batch as a truncation marker for bookkeeping and masking, and `configs/base.yaml` records
`train.bootstrap_on_timeout: true`. If the optional SMAC extension ever adds real terminal states,
it needs its own `terminated` key and the target becomes `r + γ(1 − terminated)·Q_next`.

### 2.2 `gt_coalitions` is now observation-like (your question 8)

**Decision: take the contract change rather than the approximation.** You were right that it is the
clean fix, and the moment to change a contract is before any run exists, not after.

The Oracle is our ceiling reference — it answers "does correct grouping help at all?" — so it
should not be silently wrong on one step in every episode. Done:

- `contracts.py`: `gt_coalitions` moved to the T+1 group; the module docstring explains why.
- `fake.py`: emits T+1 labels.
- `tests/test_contracts.py`: asserts the T+1 shape.
- `Architecture.md` §8: the table row moved and annotated.
- `transport.py`: one token, `torch.stack(gt[:-1])` → `torch.stack(gt)` (§4).

Callers align explicitly: `gt[:, :-1]` on the online side, `gt[:, 1:]` on the target side, exactly
like the other observation-like keys.

---

## 3. Interfaces you were waiting on

### 3.1 `dc.mixers.qmix:QMixer` (unblocks VAST-spatial)

Exactly the shape you assumed, so `VASTSpatial.build` works unchanged:

```python
class QMixer(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, *,
                 mixing_embed_dim: int = 32, hypernet_embed: int = 64): ...

    def forward(self, values, state):
        """values (B, T, n_agents) -> per-input utilities; state (B, T, state_dim).

        Returns (B, T, 1). Monotone in every entry of `values` (hypernetwork
        weights passed through abs), so IGM holds.
        """
```

For VAST you build it with `n_agents=spec.k_slots`, which is what your `build` already does.
`base_kwargs` reaches the two keyword-only options above.

**Shipped (commit `4b8d321`) and verified against your code.** `n_agents` means *number of
inputs*, not literally agents, which is what lets one class serve both the flat baseline (N
utilities) and VAST-spatial (K sub-team values). Two tests in `tests/test_mixers.py` build
`VASTSpatial` through your `build_vast_spatial` with the real `QMixer` and run it end to end:
`test_vast_spatial_builds_with_the_real_qmixer` checks it mixes over `k_slots`, and
`test_vast_spatial_runs_end_to_end_and_stays_monotone` checks shapes, that `S` rows sum to 1, and
that `dQ_tot/dq_i >= 0` through your sub-team pooling. **Your question 9 is closed; nothing in
`vast.py` needs to change.**

Design notes, in case they matter to you: both hypernetwork weight matrices go through `abs` and
the activation is ELU, so the mixer is monotone in every input (that is the IGM guarantee). The
biases are deliberately *not* constrained — only weights have to be non-negative — so `V(s)` can
shift `Q_tot` freely, including negative. There is a test pinning each of those.

### 3.2 `dc.mixers.coalition_mix:CoalitionMix`

```python
class CoalitionMix(nn.Module):
    def __init__(self, spec: EnvSpec, *, membership=None, detach: bool = False,
                 hidden: int = 64, **kw): ...
        # membership=None -> builds the learned graph net (Full / Detached).
        # membership=<MembershipProvider> -> uses it as-is (every control).

    def forward(self, q_sel, h, x, s, p, *, gt=None, mask=None,
                detach=None, temperature=1.0) -> tuple[Q_tot, S, aux]: ...
```

The provider is called keyword-only, exactly as your §6.1 specifies:
`forward(p=, x=, h=, s=, gt=, k_slots=, mask=)`, with inputs aligned `[:, :-1]` online and
`[:, 1:]` on the target side. `detach=None` means "use the constructor's value", so
`configs/algo/*.yaml` keeps working as written.

### 3.3 Run and `metrics.csv` conventions (your question 12)

Confirmed: the nine `algo` strings as you listed them; Full and Detached on the **same seeds**
(0–4) on the same machine; one row per evaluation point; empty cells for metrics a method cannot
report; `grad_gnn_td` for Full only; `mean_max_membership` and `k_eff` for Full and Detached.

Two refinements:

- **`run_id` = `{algo}_n{N}_s{seed}`** — unique, and readable in a figure legend.
- **`wall_clock_s` is cumulative *training* seconds** — collection plus learning, **excluding**
  evaluation and record dumping. Otherwise the overhead table would measure our eval I/O (which
  dumps records for methods that have memberships and not for QMIX) rather than the method itself.

### 3.4 Flat baselines are wrapped, not special-cased (new decision)

There are two mixer shapes in the codebase, and the training loop should not have to know which
one it is holding:

- **value mixers** — `(values (B, T, n), state) -> (B, T, 1)`: `QMixer`, `VDNMixer`, and the one
  VAST builds internally over K sub-teams.
- **coalition mixers** — `(q_sel, h, x, s, p, *, gt, mask, detach, temperature) -> (Q_tot, S, aux)`:
  `CoalitionMix` and your `VASTSpatial`.

A central `if algo == "qmix"` in `loop.py` is exactly the dispatch `work_division.md` forbids, so
instead `dc/mixers/flat.py` adapts a value mixer to the coalition-mixer call:
`build_flat(spec, base="dc.mixers.qmix:QMixer")`. `configs/algo/qmix.yaml` and `vdn.yaml` follow
the same dotted-path convention as your five.

**It reports `S = None`**, meaning "this method has no memberships", which is how the loop knows to
write `assignments = -1` into the dumped records — the convention from your question 5 that keeps
QMIX's ARI and switch cells empty instead of a misleading zero.

---

## 4. What I changed in your files

Five edits, all minimal. Flagging each so nothing is a surprise:

| File | Change | Why |
|---|---|---|
| `src/dc/envs/transport.py` | `torch.stack(gt[:-1], dim=1)` → `torch.stack(gt, dim=1)` | Forced by the question-8 contract change you proposed; your rollout already computed the T+1 labels |
| `src/dc/mixers/vast.py` | `forward` gains `gt=None, mask=None` (ignored); docstring updated | CoalitionMix forwards both to its provider, so every mixer takes the same call |
| `tests/test_providers.py` | `_inputs` passes `gt=batch["gt_coalitions"][:, :-1]` | gt is T+1 now, so it has to be aligned with `p` |
| `tests/test_providers.py` | two `NearestPackageProvider(offset_sign=-1)` → default | `fake.py` now stores `package - agent` (question 11). `test_nearest_honours_the_offset_sign_convention` builds its own `x` and was left alone |

**Not touched, left for you:** `tests/test_analysis.py::test_load_metrics_round_trips_a_root_of_runs`
is flaky and fails on my machine. `next(tmp_path.glob("*/metrics.csv"))` takes filesystem order,
not sorted order: here it returns `synth_full_n12_s1` first, which is the same run the test then
names explicitly, so the loader is handed one run twice and correctly raises "duplicate
(run_id, env_step)". Your loader is right; the test assumed an ordering. `sorted(...)[0]` fixes it.

---

## 5. What I need from you

### 5.1 Give the environment its own RNG stream (worth doing before any paired run)

Respawn draws from torch's **global** RNG. Full and Detached have to see identical package layouts
for the paired comparison to mean anything, and today that holds only as long as both variants
consume exactly the same number of global draws before each respawn. That is true now, but it is an
invariant nobody is checking, and if it ever breaks it breaks silently — in the one comparison the
whole project rests on. A dedicated `torch.Generator` seeded per run makes env stochasticity
independent of whatever the networks do. You already list respawn determinism as unverified.

### 5.2 Expose which package was delivered (small, optional)

`info["delivered_now"]` is a count. Your "regroup within 10 steps after a delivery" criterion really
wants the package index, so the right coalition can be checked. You already have the per-package
mask where `n_del` is computed; surfacing `delivered_idx` would let me put it in
`meta["deliveries"]`.

### 5.3 Confirm you are happy with §2.1 and §2.2

Both are decisions I made on your questions, and both touch shared files. Say if you disagree.

---

## 6. What I verified on my machine

Your side, pulled and run here (WSL2, Linux, Python 3.12, torch 2.15.0+cpu, **pandas 3.1.2**,
numpy 2.5.5 — a newer stack than you tested on):

- **165 passed**, 1 pre-existing flaky failure (§4), 1 skip (`rliable`, as designed).
- **Your 9 torch-gated provider tests ran and passed here.** You listed them as unverified because
  your sandbox had no torch, so that risk is now cleared — numpy/torch parity, random S on torch,
  and `VASTSpatial` with a stand-in mixer all hold.
- The VMAS env tests ran too: real rollouts still satisfy `validate_batch` after the T+1 change.
- You kept to the ownership rule exactly — no shared file was touched. Thank you, it made this easy.

---

## 7. My open items

- **Written:** `qmix.py`, `vdn.py`, `flat.py` (+ `configs/algo/{qmix,vdn}.yaml`, `test_mixers.py`).
- **Not yet written:** `rnn_agent.py`, `train/{replay,targets,schedules,logging,loop}.py`,
  `scripts/train.py`, then `graph_net.py`, `coalition_mix.py`, `losses/structure.py`.
- **Order change:** I am driving at **Sync A before building CoalitionMix**. The go/no-go asks
  whether anything can learn on the chosen physics, and until that is answered the coalition mixer
  has nowhere to run. QMIX + agent + replay + loop on the real env is work we need anyway (QMIX is
  a required baseline) and it exercises your env, your evaluator and my logging in one pass.
- **Not yet decided:** the training budget per run (after the throughput benchmark), the overhead
  threshold (1.5× vs 2.0×), evaluation episodes (16 vs 32), and the reward constants — all still
  open in `EXPERIMENT_PLAN.md` §10.
- **Not yet verified:** that anything learns on this physics. That is still Sync A, and it needs my
  training loop before it can happen.

---

## Update log

- **Answers (`40b3906`):** answered questions 1–14; decided bootstrap-through-timeout and the T+1
  `gt_coalitions` contract change; fixed the offset-sign mismatch in `fake.py`; dropped `rliable`
  from the `analysis` extra; set the `run_id` and `wall_clock_s` conventions and the per-machine
  experiment roots. Five edits in Akhil's files (§4). Full suite green apart from one flaky test
  of his.
- **Mixers (`4b8d321`):** `QMixer` (monotone hypernetwork, `abs` weights, free bias), `VDNMixer`
  (parameter-free sum), and `dc.mixers.flat` adapting both to the coalition-mixer call (§3.4), plus
  two algo yamls and 16 tests. **Question 9 closed:** VAST-spatial is verified end to end against
  the real `QMixer`, so Akhil is unblocked. 181 tests passing. Decided to reach Sync A before
  building CoalitionMix (§7).
