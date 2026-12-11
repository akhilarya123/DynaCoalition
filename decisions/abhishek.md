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

### 3.5 The training loop, and what it means for your side

Built and running end to end (`dc.train.*`, `dc.agents.rnn_agent`, `scripts/train.py`). Decisions
in it that touch anything you own:

| Decision | What I chose | Why |
|---|---|---|
| **Agent network** | One shared GRU for all agents, with a one-hot agent id concatenated **inside** the module | Parameter sharing as in QMIX/VDN/VAST. Doing the id inside means `spec.obs_dim` keeps meaning "what the env emits", so your env and the batch contract are untouched |
| **Replay** | Whole episodes, stored on CPU, moved per sample; default 1000 episodes | A recurrent agent has to be unrolled from the episode start, so transitions are not enough. 1000 episodes is ~0.4 GB at N=12; `base.yaml` said 5000, which would have been ~2 GB, so I lowered it |
| **`env_step` counting** | `num_envs × episode_limit` per collected round | So "env steps" means environment transitions, and your analysis x-axis is comparable across `num_envs` settings |
| **Eval environment** | A *separate* env instance, seeded `seed + 10000` | Evaluation episodes must not be the training episodes |
| **Steppable stub** | New `dc/envs/stub.py`: answers your `reset`/`step` API with contract shapes | `fake.py` generates batches but cannot be stepped, so it cannot test the collector. The stub lets the whole loop, your evaluator and the record dumping run in CI without VMAS. **It is not a simulator** — toy physics, and nothing learned on it says anything about the real task |
| **Env RNG** | The stub draws from its own `torch.Generator` | This is the property I asked you for in §5.1, done on my side so you can see the shape of it |

**Verified against your code, on a real 6400-step run** (`scripts/train.py --stub`):

- The trainer wrote all 15 `metrics.csv` columns and left `ari_contact`, `ari_all` and
  `switch_rate` empty, as agreed in your question 6.
- `python -m dc.eval.evaluator <run_dir>` consumed the 16 dumped records and merged cleanly.
- QMIX's records carry `assignments = -1`, and your evaluator correctly left ARI and switch rate
  uncomputed rather than writing a misleading 0 (your question 5).
- `dc.analysis.aggregate.load_metrics` read the run without complaint — your loader's first contact
  with a real `metrics.csv` rather than synthetic data.

So the trainer-to-evaluator-to-analysis handoff works end to end. What it has **not** seen yet is a
run on your real VMAS env, which is the next step and needs the physics configs (§5.4).

### 3.6 Sync A: the first attempt FAILED, and the cause is the reward, not the method

**Run:** QMIX, N = 12, seed 0, 512k env steps, 128 envs, 13 min
(`experiments/gpu/qmix_n12_s0`). Result: packages delivered stayed at ~0 (best eval 0.12, mean of
the last five evals 0.013) and return got *worse* over training, −2.34 → −4.90.

**My side is not the cause.** The TD loss converged to 0.006, the gradients are healthy, and the
learner found the optimum of the reward it was given. Here is that optimum:

| policy | return | packages |
|---|---|---|
| scripted "go to your nearest package" | **−22.53** | 0.25 |
| random | −0.06 | 0.00 |
| **do nothing** | **0.00** | 0.00 |
| QMIX after 512k steps | −7.05 | 0.00 |

**Doing nothing is the best policy under the current reward constants**, and QMIX spent 512k steps
correctly learning its way towards it. Note the scripted policy reaches **87.8% agent-steps in
contact**, so this is not an exploration or physics-reachability problem: agents find packages
easily, then get punished for it.

Where the −22.5 comes from, measured by turning each term off:

- **−8 from the collision penalty.** Agents crowding one package touch each other constantly, at
  0.01 per overlapping pair per step. You flagged this in your §3.2 ("slightly discourages the
  behaviour we want... It is small, but flagged"). It is not small; it is roughly 1.6 deliveries'
  worth per episode.
- **−14 from progress shaping.** Naive pushing moves packages in whatever direction agents happen
  to arrive from, which is usually not towards the goal, and `shaping_factor=10` makes that
  expensive. This one is not a bug — shaping is correctly penalising bad pushing — but it makes
  "never touch a package" a deep local optimum that epsilon-greedy cannot climb out of.

**What makes engaging pay** (scripted vs. do-nothing, same probe):

| shaping | collision | bonus | scripted | still | engaging pays? |
|---|---|---|---|---|---|
| 10.0 | 0.01 | 5.0 | −22.53 | 0.00 | no (current) |
| 10.0 | 0.0 | 5.0 | −14.41 | 0.00 | no |
| 3.0 | 0.0 | 25.0 | **+1.55** | 0.00 | yes |
| 1.0 | 0.0 | 25.0 | **+4.68** | 0.00 | yes |
| 1.0 | 0.0 | 50.0 | **+10.93** | 0.00 | yes |

**My recommendation:** `collision_penalty: 0.0`, `shaping_factor: 1.0`, `delivery_bonus: 25.0`.
That keeps a dense progress signal (so it is not a pure sparse-reward task) while making delivery
dominate, and it clears the minimum bar: a policy that engages with packages must beat one that
stands still. These are constants in `configs/env/*.yaml`, so no code of yours changes.

This is your call as the environment owner — they are your `EXPERIMENT_PLAN.md` §10 open item and
you called them placeholders. An alternative worth considering is clipping shaping at zero (reward
progress, do not punish regress), which keeps the dense signal without the deceptive trap, but that
one does touch `transport.py`.

### 3.7 What the VMAS paper says about Transport (read it before tuning anything else)

After attempt 2 failed I went to the source instead of turning more dials. Two things, both
verified rather than recalled.

**1. Stock VMAS transport (`.venv/.../vmas/scenarios/transport.py`), which we forked:**

- `shaping_factor = 100`. Ours was 10, and my retune took it to 1. Both are far below stock.
- **No collision penalty.** That term is ours, and it cost about 8 return per episode.
- **No delivery bonus.** Reward is purely the shaping difference; a package on the goal simply
  stops contributing. Our bonus is a reasonable addition for the respawn variant, but it is ours.
- VMAS ships a `HeuristicPolicy` for this task: a "dribble" controller that positions each agent
  *behind* the package relative to the goal, then pushes. That is the reference solution, and
  close to the scripted baseline you are building.

**2. The VMAS paper (Bettini et al., 2022), Section 5, Figure 4a — Transport:**

> "In the Transport environment, only IPPO is able to learn the optimal policy. This is because the
> other models, which have centralized components, have an input space consisting of the
> concatenation of all the agents' observations. Consequently, centralized architectures fail to
> generalize in environments requiring a high initial exploration like this one, where there is a
> high variance in possible joint states."

Read that carefully, because it describes us:

- The algorithms they benchmarked were **CPPO, MAPPO, IPPO, HetIPPO and a heuristic**. No QMIX,
  VDN or IQL appears anywhere in their Transport results.
- **CPPO and MAPPO failed**, and the stated reason is *having a centralized component*. QMIX's
  mixer is a centralized component conditioned on the global state. So is ours. The paper's named
  failure mode is our architectural family.
- Their budget was **400 iterations x 60,000 interactions = 24 million env steps**. Our Sync A runs
  were 512k: about **2%** of the reference budget, on a scenario where centralized methods failed
  even at 100%.

Separately, BenchMARL's published VMAS results cover Navigation, Sampling and Balance but **not**
Transport, and report Q-learning methods (IQL, VDN, QMIX) as suboptimal against actor-critic ones
on the scenarios they did run.

**What this means.** Our Sync A failure is mostly not a reward-tuning bug. We picked the one VMAS
scenario the literature flags as hard for exactly our method family, and ran it at 2% of the
reference budget. More dial-turning on `collision_penalty` was never going to close that gap.

**The useful reframing:** we do not need to *solve* Transport. The research question is whether
Full beats Detached, which is a relative comparison. The bar is "both variants learn enough to be
told apart", not "optimal policy". That is a much lower bar than the paper's, and it is the bar we
should design the next attempt against.

### 3.8 Ceiling measurement: the environment is fine, and my §3.6 diagnosis was wrong

I ported VMAS's own `HeuristicPolicy` (the "dribble" controller: stand behind the package, opposite
the goal, then push) to our five discrete actions and measured it. `scripts/heuristic_ceiling.py`,
16 episodes, N = 12, M = 4:

| reward config | policy | return | packages/ep | best | contact% |
|---|---|---|---|---|---|
| stock-like (100 / 0 / 0) | **dribble** | **+216.6** | **2.38** | 4 | 57.7% |
| stock-like (100 / 0 / 0) | naive | −173.5 | 0.06 | 1 | 89.9% |
| stock-like (100 / 0 / 0) | still | 0.00 | 0.00 | 0 | 0% |
| stock + our bonus (100 / 0 / 25) | dribble | +276.0 | 2.38 | 4 | 57.7% |
| attempt 1 (10 / 0.01 / 5) | dribble | +25.6 | 2.38 | 4 | 57.7% |
| attempt 2 (1 / 0 / 25) | dribble | +61.5 | 2.38 | 4 | 57.7% |

**Your environment is fine.** A competent policy delivers 2.38 of 4 packages per episode and
sometimes all 4. The physics you tuned support the behaviour we want.

**I was wrong in §3.6** when I wrote that "doing nothing is optimal under the current reward".
Doing nothing beats *naive approaching*, but it loses badly to competent play, in **every** reward
config including the original one — dribble earns +25.6 even at 10/0.01/5. The reward was never
inverted. What is actually true:

> Competent play scores hugely. Standing still scores zero. **Approaching a package without getting
> behind it first scores badly negative.** Random exploration only ever produces the third, so the
> gradient points away from engaging at all, and the policy settles on standing still.

That is a *deceptive reward*, not a broken one, and it is exactly what the VMAS paper means by an
environment "requiring a high initial exploration" (§3.7). The intermediate behaviour that
exploration can actually reach is punished, and the good behaviour is far away in policy space.

Note also that dribble has **lower** contact (57.7%) than naive (89.9%) while delivering 40x more.
"Agents touching packages" is not the signal; "agents on the correct side of packages" is.

**What follows for the fix.** Retuning constants cannot solve this, because the ordering is already
correct at every setting I tried. Three things that address the actual problem:

1. **Stock constants, `shaping_factor: 100`, `collision_penalty: 0`** — not because the ordering
   changes, but because it maximises the signal-to-noise of the gradient once learning starts
   (+276 vs 0 vs −172 is far easier to learn from than +25 vs 0 vs −26).
2. **Extend the shaping potential so that "get behind the package" pays.** This is the one that
   addresses the actual problem, and §3.9 explains why this form and not the obvious alternative.
3. **A curriculum**: spawn packages near the goal at first so short pushes deliver and the bonus is
   actually sampled, then move them out. `EXPERIMENT_PLAN.md` §1 already sanctions this, and it
   changes no reward code at all.

### 3.9 Why we extend the potential instead of clipping the shaping

My first instinct was to clip shaping at zero — reward goalward progress, stop punishing regress.
**That would have been a mistake**, and it is worth writing down why, because the reasoning decides
the shape of any future reward change we make.

**What our shaping is today.** `progress = (previous_shaping - shaping).sum()` with
`shaping = dist(package, goal) * factor`. That is exactly `Φ(s') - Φ(s)` for the state potential
`Φ(s) = -Σ_k dist(package_k, goal) * factor`. It is **potential-based** shaping, the form that Ng,
Harada and Russell (1999) prove leaves the optimal policy unchanged. Around any loop in state space
the potential differences telescope to zero, so no amount of circling earns free reward; only net
progress pays. (We use `Φ(s') - Φ(s)` rather than `γΦ(s') - Φ(s)`, leaving a tiny `(1-γ)Φ(s')`
bias. Stock VMAS does the same and it is universally ignored.)

**What clipping would break.** `max(0, Φ(s') - Φ(s))` is not a potential difference, so the
guarantee is gone and the telescoping argument dies: push a package goalward (+), shove it back
(0 instead of −), push again (+). Net displacement zero, reward unbounded.

**And our environment makes that exploit attractive rather than merely possible**, because
delivering respawns the package at a random location that may be far away. Oscillating one nearby
package could beat delivering it. We would have written a reward whose optimum is "jiggle a package
forever, never deliver", and QMIX is demonstrably good at finding the optimum of whatever we
actually write down (see §3.6).

**The fix that keeps the guarantee.** Make the potential richer rather than the shaping asymmetric:

```
Φ(s) = −w₁ · Σ_k dist(package_k, goal) − w₂ · Σ_i dist(agent_i, hit_pos_i)
```

where `hit_pos_i` is the point just behind agent *i*'s nearest package, opposite the goal — the
same quantity `scripts/heuristic_ceiling.py` computes for the dribble controller. Every term is a
function of state alone, so the shaping stays `Φ(s') − Φ(s)`, stays potential-based, and the
optimal policy provably does not move. No farming exploit exists.

But it supplies exactly the missing gradient: "get on the correct side of a package" now pays
continuously, instead of paying only once an agent is already competent enough to move the package
goalward. That is the exploration problem addressed without changing what optimal means.

`w₂` should start well below `w₁`, so positioning is a hint and delivery remains the objective.
Being a potential, it cannot change the optimum whatever `w₂` is — but a large `w₂` would still
slow learning by making the hint louder than the task.

**For you specifically:** `scripts/heuristic_ceiling.py` is the scripted pushing baseline you said
you were building — take it, delete yours, or replace mine, whichever you prefer. It also gives us
a "Heuristic" reference line for the final figures, which is what the VMAS paper plots.

### 3.10 Sync A attempt 3: stock constants, 5M steps — learning is real but ~100x too slow

**Run:** QMIX, N = 12, stock constants (`shaping_factor: 100`, `collision_penalty: 0`,
`delivery_bonus: 25`), 5.02M env steps, 194 min, 101 evals
(`experiments/gpu/stock/qmix_n12_s0`).

| steps | mean return | mean packages |
|---|---|---|
| 25k+ | −5.94 | 0.009 |
| 1.02M+ | −2.56 | 0.009 |
| 2.02M+ | −1.06 | 0.009 |
| 3.02M+ | +0.30 | 0.016 |
| 4.02M+ | +1.89 | 0.003 |

**Return improves monotonically across all five quintiles and never plateaus**, so this is not the
"settled into a local optimum" story I told after attempts 1 and 2. QMIX *is* learning. But
deliveries stay at noise the whole way (best eval 0.06, zero across the last ten evals) against a
heuristic ceiling of 2.38, so what it is learning is to nudge packages very slightly goalward, not
to deliver them.

**That gives us a rate, which is more useful than another absence.** After the first quintile,
return gains about **+1.48 per million env steps**. Extrapolating against the measured ceiling:

| target | env steps needed | hours per run | x15 for the must-run grid |
|---|---|---|---|
| +50 return | 32M | 21 h | 315 h |
| +276 (heuristic parity) | 185M | 119 h | 1,780 h |

**This settles the "why not just run 24M like the paper" question with a measurement rather than an
argument.** 24M would reach roughly +30 return and almost certainly still ~0 deliveries. Brute
force is not a path: the budget needed is two to three orders of magnitude beyond what the grid can
afford, and the grid needs fifteen runs of whatever we choose, paired on one machine.

**So the task has to become learnable at ~2M steps per run.** That is a property of the environment
and reward, not of the learner, and it is the decision in §3.9 (extend the shaping potential so
positioning pays) plus a near-goal curriculum. Those are the only levers that change the rate
rather than the duration.

**One more reading of the data, worth your eye.** Deliveries do not trend upward at all while
return climbs steadily. Under `shaping_factor: 100`, pushing a package from distance 1.0 to 0.15
earns about 85, while delivery pays 25 — so shaping dominates the bonus by roughly 3x, and a policy
can improve its return indefinitely without ever finishing a delivery. If we keep stock constants,
the delivery bonus should probably rise well above the shaping a package can yield, so that
finishing is worth more than hovering.

### 3.11 Sync A PASSES: potential shaping gets QMIX delivering

Two levers, tested on the fast setting (N=6, M=2, 100-step episodes, 2M steps, one seed each).

**TD(lambda), lambda 0 vs 0.6** -- `EXPERIMENT_PLAN.md` Section 2 asked for this and I had skipped it:

| | return by fifth | evals with a delivery |
|---|---|---|
| lambda = 0.0 | -0.85, 1.69, -0.81, 0.57, -0.73 | 0/41 |
| lambda = 0.6 | 0.46, 2.28, 1.21, 2.89, 3.25 | 5/41 |

Monotone improvement where one-step TD just oscillates. Now the default in `base.yaml`.

**Potential shaping for positioning** (Section 3.9), both arms with lambda = 0.6:

| | packages by fifth | last-5 evals | best eval |
|---|---|---|---|
| plain | 0.000, 0.008, 0.016, 0.008, 0.008 | 0.000 | 0.06 |
| **shaped** | 0.016, 0.016, 0.023, 0.117, **0.234** | **0.3125** | **0.62** |

**42% of the dribble ceiling (0.75), and still climbing steeply.** The control stayed flat at ~0.01
for two million steps. The only difference is rewarding agents for reaching the point behind a
package, which is precisely the gradient the exploration problem was missing -- and because it is a
state potential, the optimal policy provably has not moved.

`dc.envs.shaping` implemented it as a wrapper so `transport.py` stayed untouched. **Akhil has since
implemented the same potential inside the environment** (`agent_shaping_factor`), which is the
better home: re-baselined at respawn alongside the package term, and with `shaping_gamma`
available. New configs name his; the wrapper is deprecated but kept, because the finished N=6 grid
records it in its `config.yaml` and deleting it would make those runs non-reproducible.
`tests/test_shaping.py` pins that the two produce identical rewards (worst case 9.5e-07). One methodological consequence: the shaped env has a different reward, so **`return`
is not comparable across shaped and unshaped runs**. Packages delivered and ARI are. Every method
in the grid must use the same env config or the return axis in the figures is meaningless.

A reproducibility check fell out for free: the `plain` run reproduced the earlier lambda = 0.6 run's
quintiles exactly, so runs are deterministic given config and seed -- which the paired Full vs
Detached comparison depends on.

### 3.12 Open worry: membership saturation (the diagnostic is already firing)

On the first real-env smoke of `CoalitionMix`, `full` reached **mean_max_membership = 0.992 after
roughly 78 updates**, with `grad_gnn_td` already down at 0.0009.

That is the failure mode `Architecture.md` Section 7 names: sharp memberships saturate the softmax,
the TD gradient into the graph net vanishes, and **the full method silently becomes the ablation**.
If that holds over a real run, Full vs Detached compares a variant against itself and reports a
null for an uninteresting reason.

It did persist, and the diagnostics showed it was not the failure I first named. Measured
trajectory, both variants:

```
step   6,400  maxmemb 0.30  k_eff 3.00
step  51,200  maxmemb 0.997 k_eff 1.00
step 352,000  maxmemb 0.998 k_eff 1.00
```

Then, with a first round of fixes, `k_eff` went to **0.87 -- below 1**. That is the tell: the
agents were not collapsing into one coalition, they were collapsing into the **background slot**.

**Why the background is a free degenerate optimum.** With every agent in column 0 the coalition
columns are empty, so `L_cut` gives ~0 (not -1) and `L_cap` gives 0, while a hard background
assignment also minimises the entropy term. Sharpening therefore pays for nothing and the
memberships carry no grouping at all. Neither of the two terms meant to prevent degenerate
groupings can see this case, because both look only at the coalition columns.

**Three changes, all in `configs/base.yaml` except the last:**

1. `temperature`: start 2.0 (was 1.0), annealing from 50% rather than 80%.
2. `beta_sharp`: **starts negative**, -0.02 -> +0.05. `L_sharp` is the row entropy, so a negative
   weight *rewards* soft memberships during exploration and then flips to sharpen at the end.
3. **A new `background_loss`** in `dc.losses.structure`: the mean background mass, weight
   `beta_bg: 0.05`. This is a deviation from `Architecture.md` Section 5 and I want your view on
   it. The background slot exists so genuinely unassigned agents still get TD gradient; this term
   discourages *hiding* there without forbidding it. Two tests pin the behaviour, including one
   asserting that hiding everyone in the background now costs more than grouping them.

A methodological note for both of us: **short smoke runs cannot validate these schedules.** They
are defined as fractions of the training budget, so a 120k-step smoke compresses a 2M-step
schedule 16x and `beta_sharp` crosses zero after 77k steps instead of 1.3M. The first "fix" looked
like it failed when it had only been fast-forwarded.

### 3.13 First key experiment: the method works, and Full vs Detached is a dead heat

Fast setting with potential shaping, 2M steps, **one seed each**, so this is a signal and not yet a
result.

| | packages by fifth | last-10 evals |
|---|---|---|
| **full** | 0.008, 0.039, 0.570, 0.898, **1.000** | **1.0063** |
| **detached** | 0.008, 0.078, 0.484, 0.914, **0.984** | **1.0125** |
| QMIX, same setting | 0.016, 0.016, 0.023, 0.117, 0.234 | 0.313 |
| dribble heuristic | -- | 0.75 |

**CoalitionMix beats flat QMIX by about 3.2x** on the same env, seed and budget, and both variants
**beat VMAS's own hand-coded heuristic**. That is the method result, and it is a good one.

**On the research question, the two variants are indistinguishable in performance**: 1.0063 vs
1.0125. But they are *not* doing the same thing, which is the interesting part:

| | ARI(contact) | ARI(all) | switch rate | k_eff | mean max membership |
|---|---|---|---|---|---|
| full | 0.310 | 0.154 | **0.044** | 3.00 | 0.445 |
| detached | 0.313 | 0.144 | **0.000** | 2.07 | 0.642 |

**Detached's switch rate is exactly zero**: its grouping is completely static, the argmax assignment
never changing between timesteps anywhere in evaluation. Full's groups move, use three coalitions
rather than two, and stay softer. So reward-shaped grouping produces *measurably different* groups
of *equal quality* (ARI 0.310 vs 0.313) and *equal usefulness* (packages 1.006 vs 1.013).

That lands on a pre-registered row of `EXPERIMENT_PLAN.md` Section 8:

> TD gradient healthy, memberships soft, groupings differ, performance equal -> **Real finding:
> reward reshapes groups but doesn't improve performance. Report it.**

And the diagnostics back that reading rather than a training failure: `grad_gnn_td` was 7.68
mid-run, memberships never saturated, `k_eff` stayed at or above 2.

Two of our own success criteria are missed, honestly reported: ARI(contact) is 0.31 against a 0.5
target, and "stable but not frozen" (switch rate <= 0.02) fails in **both** directions -- Full too
switchy at 0.044, Detached literally frozen at 0.000.

**Next:** five seeds, which is what turns this into a result. `scripts/run_grid.py` runs the
must-run set (QMIX, Full, Detached x 5 seeds, paired, same machine) with bounded concurrency and
skips runs that already finished, so it can be stopped and restarted.

---

### 3.14 The full ablation ladder, 5 seeds: the hypothesis fails, and random noise wins

30 runs at N=6 (`transport_fast_shaped`, 2M steps, seeds 0-4) plus a 2M N=12 probe. Score is the
mean of the last 5 evaluations; the dribble heuristic reaches 0.75, but it is a reference point,
**not a hard cap** -- §3.13 saw 1.0 on a lucky seed.

| method | grouping | packages | % of 0.75 |
|---|---|---|---|
| vdn | none, plain sum | 0.010 | 1% |
| qmix | none, one monotone mixer | 0.225 | 30% |
| oracle | **ground truth** (contact) | 0.335 | 45% |
| poscluster | spatial k-means | 0.402 | 54% |
| detached | learned, no TD gradient | 0.537 | 72% |
| full | learned, with TD gradient | 0.542 | 72% |
| **random_s** | **Dirichlet noise, fresh every step** | **0.603** | **80%** |

**Random noise is first. Ground truth is fifth.**

Paired on the same 5 seeds, 95% CI. Only three contrasts survive:

| contrast | diff | 95% CI | |
|---|---|---|---|
| random_s - qmix | **+0.378** | [+0.222, +0.533] | significant, 5/5 seeds |
| qmix - vdn | **+0.215** | [+0.045, +0.385] | significant, 5/5 seeds |
| **soft - hard memberships** | **+0.192** | [+0.030, +0.354] | significant, 5/5 seeds |
| full - detached | +0.005 | [-0.398, +0.408] | null |
| random_s - full | +0.060 | [-0.256, +0.376] | null |
| full - qmix | +0.318 | [-0.065, +0.700] | trend only |

**What predicts performance is softness, not correctness.** Sorted by `mean_max_membership`:

| method | mean_max_memb | k_eff | packages |
|---|---|---|---|
| oracle | 1.000 (hard) | **1.31** | 0.335 |
| poscluster | 1.000 (hard) | 3.00 | 0.402 |
| detached | 0.663 (soft) | 2.00 | 0.537 |
| random_s | 0.521 (soft) | 3.00 | 0.603 |
| full | 0.432 (soft) | 3.00 | 0.542 |

The three soft providers cluster at 0.54-0.60, the two hard ones at 0.34-0.40, and the gap holds on
every seed.

**Mechanism.** `Q_tot = sum_k g_k(Q_k)` with `Q_k = sum_i S[i,k] w_i q_i`. When `S` is soft every
slot receives a little of every agent, so each `Q_k` is roughly a scaled copy of the whole team's
utility sum and `Q_tot` becomes a sum of K monotone functions of the same number -- a flexible
learned monotone curve on top of VDN, strictly more expressive than QMIX's single hypernetwork.
When `S` is hard each slot sees only its own disjoint subset, which commits to a partition and
discards information if that partition is not how credit actually splits. The oracle is worst
because it is hard *and* degenerate: contact is rare at N=6, so nearly every agent sits in the
background slot and `k_eff = 1.31` -- the ground-truth grouping collapses to about one coalition.

**Conclusion: the gain comes from the mixer's functional form, not from coalition discovery.** The
TD gradient demonstrably *does* move the groupings (switch rate 0.061 vs 0.000, k_eff 3 vs 2, on
all 5 seeds) and it does not matter. That is a cleaner negative than "the ablation did nothing".
This is the pre-registered EXPERIMENT_PLAN.md Section 8 row for "controls match the method".

**Caveat 1 -- random_s is confounded.** It runs `mode: iid`, fresh noise every step (switch rate
0.751), so its win could be expressiveness *or* noise acting as a regulariser. A `uniform_s`
provider with `S` fixed at `1/(K+1)` separates them in 5 runs. Not yet run.

**Caveat 2 -- nothing has converged.** Every method is still climbing steeply at 2M; the 4th
quarter roughly doubles the 3rd. Second-half slopes per 1M steps: qmix +0.230, oracle +0.259,
poscluster +0.320, detached +0.394, full +0.426, random_s +0.506. **So the table above ranks
learning speed, not asymptote**, and the soft-vs-hard result is not yet known to survive to
convergence. This is the single biggest threat to Section 3.14's headline.

**Caveat 3 -- §3.13 is not comparable to this grid.** The shaping implementation changed in
d9e8cf5 (switched to Akhil's in-env agent shaping) between the two, so §3.13's 1.0 packages and
this grid's 0.542 are different reward functions, not seed variance alone.

**Caveat 4 -- the soft-vs-hard split is POST HOC, and I oversold it above.** I formed the
soft/hard grouping after looking at the results, and only the *pooled* contrast reaches
significance. Decomposed:

| contrast | diff | 95% CI | |
|---|---|---|---|
| soft - {oracle, poscluster} pooled | +0.157 | [+0.013, +0.301] | significant, 5/5 |
| soft - oracle alone | +0.232 | [-0.043, +0.506] | **not** significant |
| soft - poscluster alone | +0.082 | [-0.121, +0.284] | **not** significant, 3/5 |

Pooling two providers halves the variance, which is what manufactures the significance. Neither
hard provider is individually distinguishable from the soft ones. So the correct status is:

* **Confirmatory** (pre-registered, EXPERIMENT_PLAN.md Section 8): Full vs Detached is null,
  +0.005 [-0.398, +0.408]. *That* is the project's main result and it stands.
* **Exploratory**: softness predicts score. One nominally significant post-hoc contrast, no
  multiplicity correction, grouping chosen after seeing the data. It is a hypothesis, not a
  finding, and the report must label it that way.

**Pre-registering the test that would make it confirmatory.** The softness hypothesis makes a
falsifiable out-of-sample prediction, and `uniform_s` (maximal spreading, `S = 1/(K+1)`, zero
noise) is the instrument. **Written down before the runs exist:**

* If softness drives performance, `uniform_s` is the softest provider possible and should land
  with `full`/`detached`/`random_s` at roughly **0.5-0.6 packages**, clearly above `oracle`
  (0.335).
* If instead `random_s` won on noise-as-regularisation, `uniform_s` has no noise and should fall
  toward QMIX, roughly **0.2-0.3**.
* If it lands near `oracle` or below, the softness story is dead and the honest conclusion is that
  the mixer's K-slot form helps (random_s - qmix = +0.378, the one robust positive) while nothing
  about membership content matters at all.

These three intervals are disjoint and the prediction is recorded before the data, so whatever
`uniform_s` returns is a real test rather than another story fitted after the fact.

**N=12 does not learn.** QMIX, 2,009,600 steps, curriculum radius 0.6 for the first half: deliveries
by fifth 0.031, 0.047, 0.125, 0.078, 0.109, ending at 0.050 = **1.7% of the 2.88 ceiling**, best
single eval 0.5. Flat, not slow -- there is no trend to extrapolate, so more steps is not a claim
the data supports. N=12 is a documented scaling limitation.

**Known defect in our own figures.** `figures/grid/null_result.md` prints "Environment problem:
QMIX does not learn" because the threshold is hardcoded at 0.5 packages for N=12/M=4. At N=6, QMIX
at 0.225 against a 0.75 reference is learning and beats VDN significantly. The threshold needs to
scale with the ceiling. Not yet fixed; it is committed and would mislead a reader.

### 3.15 Why the task did not reward coalitions, and an environment that does

> **The code behind 3.15 and 3.18 is NOT on `main`.** It lives on a local branch, `env-coalition`
> (3 commits, never pushed), on purpose: changing the task mid-project is a decision to take
> together, not to discover in a diff. These two sections are on `main` anyway, so the record has
> no holes and 3.19's citation resolves. The branch holds exactly this and nothing else:
>
> | path | what it is | status |
> |---|---|---|
> | `configs/env/transport_coalition.yaml` | the N=6 / M=4 coalition-critical task | new file |
> | `scripts/coalition_gate.py` | scripted partition / swarm / dribble ceilings | new file |
> | `experiments/coalition_env/{full,detached}_n6_s0/` | the n=1 runs reported in 3.18 | new output |
>
> **No existing file is modified.** `src/dc/envs/transport.py` is byte-identical to `main` -- the
> `package_max_speed` experiment described below was reverted. Nothing on `main` reads the new
> config, so merging it could not change any existing number.
>
> To read it without checking out: `git show env-coalition:configs/env/transport_coalition.yaml`.
> Whether it gets merged is the open question -- say so in your next reply either way, because an
> argument against it is just as useful as agreement.

Section 3.14 found that *which* coalition forms does not matter: random noise (0.603) beat ground
truth (0.335). That section blamed "the task is too small". That was wrong, or at least shallow.
The real reason is physics, and it is measurable.

**The stock task actively rewards NOT forming coalitions.** Friction is a fixed *subtraction*
(`force = package_friction * package_mass = 0.93 * 3.0 = 2.79`), and each agent contributes
`agent_u_multiplier = 2.0`. So near the pushing threshold every marginal agent is superlinearly
valuable:

| agents on one package | force | net | acceleration |
|---|---|---|---|
| 1 | 2.0 | -- | **still delivers, at 0.005/step** (see the correction below) |
| 2 | 4.0 | 1.21 | 0.40 |
| 3 | 6.0 | 3.21 | 1.07 |
| 6 | 12.0 | 9.21 | **3.07** |

Six agents accelerate a package **7.6x** faster than two.

**Correction (added later, and it matters more than the table).** The "1 agent cannot move it" row
is **wrong**, and Akhil had already recorded why in his own `akhil.md` 4.3: *"A single pusher is not
stuck under friction. I predicted it would be, and it was not: k=1 creeps at about 0.005 units/step
(200 steps per unit)."* VMAS applies Coulomb friction only to something already moving, so a lone
agent gets a small kick every step. I re-measured it directly: **one agent delivers a package 1.0
units away in 201 steps, two in 107.** The force threshold `k * u > friction * mass` that this whole
task was designed around **does not hold in VMAS**. Coalitions were never physically required --
only faster. See 3.21. "Swarm one package, deliver it, swarm the
next" therefore beats splitting into crews. **The method did not fail to find coalitions; it
correctly found that coalitions are the wrong strategy here.**

**The gate.** `scripts/coalition_gate.py` tests this with scripted policies only -- no learning,
minutes not hours. All three share the same dribble primitive and differ *only* in which package
each agent is sent to: `partition` (balanced crews, one package each, in parallel), `swarm`
(everyone on the package nearest the goal, serially), `dribble` (each agent to its own nearest
package -- what uncoordinated play looks like).

**Two things hid the question in `transport_fast_shaped`, and neither was the physics:**

1. **100-step episodes are shorter than one delivery cycle.** At 100 steps nobody completes more
   than one delivery, so working two packages in parallel has no room to pay. At 400 steps the
   ordering flips: partition 3.22, swarm 2.62.
2. **At M=2, greedy already gets the right answer.** "Walk to your nearest package" splits 6 agents
   3/3 by accident. partition 3.22 vs dribble 3.19 -- **a 1% edge for coordinating.** There was
   nothing for coalition formation to add.

**A dead end worth recording.** I expected to need a cap on package speed (`max_speed`, which VMAS
`Landmark` supports and we never passed) so that extra pushers stop helping once a crew reaches
`v_max`. I implemented it and swept it. **It does nothing** at any setting that matters -- packages
move at ~0.08 and the useful caps sit far above that; at 400 steps `none`, 0.12, 0.10 and 0.08 give
*identical* results. The code was reverted, so `src/dc/envs/transport.py` is **byte-identical to
main** and Akhil's file is untouched. The fix was episode length and package count, not physics.

**The configuration that works: `configs/env/transport_coalition.yaml`.** N=6, M=4, 200-step
episodes, stock mass. Two agents are needed to move a package, so 6 agents form at most **3 crews
against 4 packages** -- the team must agree to *leave one package alone*. Spreading evenly puts 1-2
agents on each and a lone agent cannot move a package at all. `k_slots: 5` keeps the contracts.py
rule K > M (the N/2 default of 3 would violate it); no code change, only existing kwargs.

Scripted ceilings, 96-128 episodes:

| M | partition | swarm | dribble (greedy) | edge for coordinating |
|---|---|---|---|---|
| 2 (stock) | 3.22 | 2.62 | 3.19 | **+1%** |
| 3 | 1.82 | 1.67 | 1.81 | +1% |
| **4** | **2.23** | 1.72 | 1.76 | **+27%** |
| 5 | 2.47 | 1.80 | 1.82 | +36% |

M=2 and M=3 are flat; the edge appears only once packages outnumber feasible crews. **M=4 raises
the signal our method is supposed to exploit from 1% to 27%**, and greedy play becomes the *worst*
policy rather than the best. M=5 is stronger still (+36%) but needs K=6 = N, which makes slots as
numerous as agents; M=4/K=5 is the better trade. 200-step episodes beat 400 on both signal and
cost.

**Status: not yet validated under learning.** A scripted ceiling is not a learning result. The open
risk is the N=12 failure mode -- a harder task that simply does not take off (3.14). M=4 with
200-step episodes is a harder problem than `transport_fast_shaped`, so a viability probe was
run; 3.18 reports what it found. **Nothing here is merged**: this lives on the local `env-coalition` branch pending a
decision, because changing the task mid-project is the kind of thing to agree on rather than
discover in a diff.

### 3.16 Extending to 3M: the 2M ladder was substantially measuring learning SPEED

Section 3.14 caveat 2 warned that nothing had converged at 2M. It had not. `full` and `poscluster`
were resumed from their 2M checkpoints to a uniform 3M, all 5 seeds, same machine.

| | at 2M | at 3M | change |
|---|---|---|---|
| full (soft) | 0.512 | **0.650** | +0.138 |
| poscluster (hard) | 0.460 | **0.627** | +0.167 |
| full - poscluster | +0.052 | **+0.022** | gap narrowed |

Paired at 3M: **+0.022 [-0.363, +0.408], 2/5 seeds.** Still null, and now narrower than at 2M.

**Two things follow.**

1. **The 2M numbers were not asymptotes.** Both methods gained ~0.15 packages from 50% more
   training, which is larger than most of the between-method differences the 3.14 table reported.
   Any ranking read off 2M is a ranking of how fast a method climbs, not where it ends up.
2. **It damages the softness hypothesis (caveat 4).** `poscluster` is a *hard* provider
   (`mean_max_membership` = 1.000) and at 3M it reaches 0.627 -- above where every *soft* provider
   stood at 2M. Given more steps the hard provider caught up. If softness were the mechanism the
   gap should have persisted or widened; it shrank by more than half.

   This is not yet decisive, because `oracle` (the other hard provider, and the weak one) and the
   soft providers were NOT extended, so the pooled soft-vs-hard contrast cannot be recomputed at
   3M. But the one hard-vs-soft pair we *can* compare at equal budget says the difference is
   mostly speed.

**A trap this nearly walked into, now fixed in the tooling.** The first 3M report printed
`full - qmix = +0.425 SIGNIFICANT` and `full - oracle = +0.315 SIGNIFICANT`. Both are artefacts:
only `full` and `poscluster` were extended, so those contrasts compared a 3M arm against a 2M one
and measured the training budget, not the method. `scripts/ladder_report.py` now refuses any
contrast whose arms differ by more than 5% in env steps, and refuses the pooled soft-vs-hard
grouping outright when budgets are unequal. **The published numbers for any future partial
extension must come from the guarded script**, because the unguarded version produces exactly the
kind of significant-looking result that is entirely an artefact of who got more compute.

**What still stands, unchanged and at equal budgets:**

* `random_s - qmix` = **+0.378 [+0.222, +0.533]**, 5/5 seeds. The K-slot mixer beats flat QMIX.
  This is the project's one robust positive.
* `qmix - vdn` = **+0.215 [+0.045, +0.385]**, 5/5 seeds. Monotone mixing beats a plain sum.
* `full - detached` at 2M = **+0.018 [-0.384, +0.419]**. The pre-registered question is null.

### 3.17 The pre-registered test resolves: a CONSTANT matrix is as good as any coalition

Caveat 4 pre-registered three disjoint predictions for `uniform_s` (`S = 1/(K+1)` everywhere,
forever: maximal spreading, zero noise, zero information) before the runs existed. The result,
5 seeds, 2M steps, matched budget:

**`uniform_s` = 0.542** -- squarely in the **0.5-0.6** band, the one predicted if *spreading*
drives performance. Not the 0.2-0.3 band that noise-as-regularisation predicted, and nowhere near
`oracle`.

| contrast | diff | 95% CI | |
|---|---|---|---|
| uniform_s - random_s | -0.075 | [-0.235, +0.085] | indistinguishable |
| uniform_s - full | +0.030 | [-0.310, +0.370] | indistinguishable |
| uniform_s - qmix | **+0.343** | [+0.136, +0.549] | **significant, 5/5 seeds** |

**Two conclusions, both clean.**

1. **The noise story is dead.** `random_s` resamples memberships every step; `uniform_s` never
   changes. They are statistically identical (-0.075, CI straddling zero). Whatever `random_s`
   was buying, it was not regularisation.
2. **Coalition content contributes nothing.** The full ladder, ordered by how much task
   information the memberships carry:

   | provider | information in S | packages |
   |---|---|---|
   | oracle | ground-truth contact groups | 0.310 |
   | poscluster | spatial k-means | 0.460 |
   | detached | learned, structure losses only | 0.495 |
   | full | learned, structure + TD gradient | 0.512 |
   | **uniform_s** | **none -- a constant** | **0.542** |
   | random_s | none -- noise | 0.617 |

   **The two providers carrying zero information are the two best.** A constant matrix beats flat
   QMIX by +0.343 with 5/5 seeds, which is the same effect size as every learned variant.

**So the mechanism is settled: the gain over QMIX is the mixer's functional form, not coalition
discovery.** With `S` spread evenly, each `Q_k = sum_i S[i,k] w_i q_i` is a scaled copy of the
whole team's utility sum, so `Q_tot = sum_k g_k(Q_k)` is a sum of K monotone functions of one
number -- a flexible learned monotone curve on top of VDN, strictly more expressive than QMIX's
single hypernetwork. Nothing in that argument requires the memberships to mean anything, and the
experiment confirms they do not have to.

**What this does to the project's claims.**

* **Honest positive:** the CoalitionMix architecture reliably beats flat QMIX (+0.34 to +0.42
  across providers, 5/5 seeds). That result is real and survives every control.
* **Honest negative:** the coalition *mechanism* -- the thing the method is named after -- is
  inert on this task. `full` vs `detached` is null (+0.018), and both are matched by a constant.
* The right framing for the report is therefore an **ablation that isolates where a method's gain
  actually comes from**, and finds it is not where the method claims. That is a stronger
  contribution than a 3% win would have been, and the constant-matrix control is what makes it
  airtight.

**Caveat carried forward from 3.16.** The pooled soft-vs-hard contrast is +0.157 [+0.034, +0.280]
at 2M with `uniform_s` included, but 3.16 showed `poscluster` (hard) closes most of that gap by
3M. So "soft beats hard" is probably also a learning-speed effect and must not be reported as an
asymptotic one without extending `oracle` and the soft providers to a matched 3M.

### 3.18 The coalition-critical environment does not rescue the hypothesis either

Section 3.15 built `transport_coalition.yaml` precisely because the stock task rewards swarming
over splitting. The scripted gate confirmed it worked: coordinating is worth **+27%** there
(partition 2.23 vs greedy 1.76) where it was worth **+1%** on `transport_fast_shaped`. If the TD
gradient into `S` were ever going to pay, this is the task where it should.

`full` and `detached`, same seed, same budget, 1.5M steps:

| | last-5 | best | mean_max_membership |
|---|---|---|---|
| full | **2.188** | 2.438 | 0.200 -> 0.408 |
| detached | **2.125** | 2.250 | 0.200 -> **0.677** |

Matched trajectories, last-5 mean at each checkpoint:

| steps | full | detached |
|---|---|---|
| 500k | 0.050 | 0.025 |
| 750k | 0.087 | 0.125 |
| 1.00M | 0.188 | 0.487 |
| 1.25M | 0.950 | 0.988 |
| 1.50M | 2.050 | 2.013 |

**They are the same curve.** Both reach the scripted *coordinated* ceiling (2.23) from a start of
0.2 memberships, and neither leads at any checkpoint by more than noise.

**This is the strongest form of the negative result the project has.** It is one thing to find no
effect in the task you were given. It is another to diagnose *why* the task could not show the
effect (3.15: friction makes swarming superlinearly better than splitting), build a task that
provably can (the gate: +1% -> +27%), confirm the method learns there (2.19, matching the scripted
coordinated policy), and *still* find the ablation makes no difference. The hypothesis has now
failed on a task chosen to favour it.

**A detail that closes off the obvious rescue.** `detached` sharpens its memberships *more* than
`full` (0.677 vs 0.408) while performing identically. So the gradient into `S` does change the
memberships -- 3.14 already showed that -- and sharper memberships do not help either. Membership
quality, membership sharpness and membership information content have now each been varied
independently, and none of them moves performance:

| what was varied | how | effect on packages |
|---|---|---|
| information content | oracle / poscluster / learned / constant / noise (3.17) | none |
| noise vs determinism | random_s vs uniform_s (3.17) | none |
| sharpness | detached 0.677 vs full 0.408 (here) | none |
| whether the task rewards grouping | +1% vs +27% coordination edge (3.15, here) | none |

**Caveat: n = 1.** One seed per arm. This is a go/no-go signal, not a result, and it would need
3-5 seeds to appear in a report as evidence. What it is sufficient for is the decision it was run
to inform: **a full ladder on this environment is not worth a night of compute**, because the
contrast it would measure is flat on the one seed we have, in the direction the other 35 runs
already point.

The environment itself remains worth keeping. It is the cleanest demonstration we have that the
*architecture* works -- both variants go from nothing to the scripted coordinated ceiling in 1.5M
steps on a task where greedy play is the worst strategy.

**Where this lives.** On the `env-coalition` branch with 3.15, not on `main`; see
the box under 3.15 for what the branch contains.

### 3.19 Soft-vs-hard was a learning-speed artefact: falsified at a matched 3M

Caveat 4 flagged the soft-vs-hard split as **post hoc and exploratory**, and 3.16 suspected it was
a speed effect. `oracle` and `random_s` were extended to 3M so the contrast could be tested at a
matched budget with both groups represented (`full` + `random_s` soft, `oracle` + `poscluster`
hard -- 2 v 2, same five seeds, same machine, only the budget changed):

| | soft | hard | difference | |
|---|---|---|---|---|
| at 2M | 0.565 | 0.385 | **+0.180 [+0.012, +0.348]** | significant, 4/5 |
| at 3M | 0.630 | 0.565 | **+0.065 [-0.037, +0.167]** | **not significant**, 4/5 |

**The effect does not survive.** Who gained from the extra 1M steps says why:

| provider | | 2M | 3M | gain |
|---|---|---|---|---|
| oracle | hard | 0.310 | 0.503 | **+0.193** |
| poscluster | hard | 0.460 | 0.627 | +0.167 |
| full | soft | 0.512 | 0.650 | +0.138 |
| random_s | soft | 0.617 | 0.610 | -0.007 |

The *hard* providers gained most and the best soft one gained nothing. Hard memberships were not
worse -- they were **slower**, and `oracle` in particular was badly mis-ranked at 2M: it looked
like the worst provider in the ladder (0.310, below flat `poscluster`) and at 3M it is mid-pack
at 0.503, having gained more than anything else in the study.

**So the exploratory hypothesis is dead, and that is the correct outcome.** It was labelled
exploratory in 3.14 caveat 4, a falsifiable prediction was pre-registered, and a matched-budget
test killed it. Nothing from it should appear in the report as a finding; it belongs there as a
worked example of why a post-hoc subgroup split at a single training budget cannot be trusted.

**The ladder's final, defensible state.** Everything below is at a matched budget:

| claim | evidence | status |
|---|---|---|
| Monotone mixing beats a plain sum | `qmix - vdn` +0.215 [+0.045, +0.385], 5/5 | **robust** |
| The K-slot mixer beats flat QMIX | `random_s - qmix` +0.378 [+0.222, +0.533], 5/5; `uniform_s - qmix` +0.323 [+0.162, +0.483], 5/5 | **robust** |
| Membership *content* is irrelevant | a constant `S = 1/(K+1)` matches every learned variant (3.17) | **robust** |
| The TD gradient into `S` helps | `full - detached` +0.018 [-0.384, +0.419] at 2M; same curve on the coalition env (3.18) | **null, twice** |
| Softness predicts performance | +0.180 at 2M, **+0.065 ns at 3M** | **falsified** |
| Grouping *quality* predicts performance | `oracle` ends mid-pack after being last at 2M | **no** |

One positive that survives every control, one pre-registered null that replicates on a second
task built to favour it, and one exploratory hypothesis that the project generated and then
falsified itself.

### 3.20 Heterogeneity does NOT make membership content matter; the collision tax works [HALF RETRACTED BY 3.24]

> **The mass half of this section is WRONG and must not be cited.** `coalition_gate.py`
> could not see package mass at all: `assign` and `partition` differed only in agent
> STRENGTH, so with equal-strength agents they were the same function and the reported
> `assign - partition = 0.00` was arithmetic, not physics. The *strength* result below
> (`gate_hetboth`, -0.07) is a real measurement; every *mass* result is vacuous. See 3.24.


> **Code on the branch, not `main`.** The per-package `package_mass` and per-agent
> `agent_u_multiplier` knobs and the rewritten `coalition_gate.py` live on `env-coalition`
> with the rest of the env work; see the box under 3.15. Both knobs accept a scalar, so no
> existing config or caller changes behaviour. 287 tests pass there.

3.15 fixed one symmetry (M=2 -> M=4 made coalitions necessary). A second one survived it, and it
is the one that bites: **every package has the same mass and every agent the same strength**, so
any balanced split is as good as any other and the grouping `{1,2}|{3,4}` is isomorphic to
`{1,3}|{2,4}`. A membership matrix then only ever needs to encode "make three groups of two" --
never *who with whom* -- which is most of the way to what a constant matrix already gives for free.
That is a candidate explanation for the whole 3.17 result, and it is cheap to test.

Two knobs added to `transport.py`, each accepting a scalar (existing behaviour, existing configs
and callers untouched) or a per-element sequence: per-package `package_mass`, and per-agent
`agent_u_multiplier`. 11 tests in `tests/test_heterogeneous.py`, including one that checks the mass
knob bites in simulation rather than only on the `Landmark` object. 287 pass.

`coalition_gate.py` was rewritten around the sharper question -- **does the RIGHT coalition beat
ANY coalition?** -- with a mass- and strength-aware `assign` policy scored against the blind
balanced `partition`. 128 episodes (32 was pure noise: it put the 3.15 homogeneous baseline at
1.81/1.66 where 128 episodes reproduces the recorded 2.18/1.74).

| setting | assign | partition | swarm | dribble | **assign − partition** |
|---|---|---|---|---|---|
| homogeneous (3.15 baseline) | 2.18 | 2.18 | 1.74 | 1.84 | **0.00** |
| heterogeneous packages (2/3/4/5) | 1.75 | 1.75 | 1.52 | 1.60 | **0.00** |
| + heterogeneous agents (1,1,1/3,3,3) | 1.51 | 1.58 | 1.65 | 1.66 | **−0.07** |
| extreme (0.5x3, 4x3; mass 3,3,3,8) | 1.40 | 1.58 | 1.73 | 1.38 | **−0.18** (return +6.2) |

**The answer is no, and the reason is structural.** In this physics **over-assigning is free**:
force adds linearly against a fixed friction subtraction, so an extra agent on a package always
helps and never hurts. The only way a coalition can be "wrong" is by being too *small*, and with
respawn plus 200-step episodes the team simply recovers. There is no such thing as a
wrong-but-feasible coalition here, so there is nothing for membership content to encode.
Note the third and fourth rows: once agents differ, **swarm becomes competitive again** (1.65,
1.73), because pooling all strength clears any threshold.

**This closes off the direction rather than opening it.** Making content matter needs a physics in
which *too many agents on one package is actively harmful*. Friction cannot express that, and
3.15 already showed `package_max_speed` does nothing. Heterogeneity was the best remaining idea and
it fails on a scripted test, which is exactly what the gate is for: **this cost an hour instead of
a night.**

**The one lever that did work: `collision_penalty`.** It is a reward term, so it cannot move
delivery counts -- but it taxes crowding, and it taxes swarming two to four times harder than
partitioning:

| setting | swarm return 0 -> 0.25 | partition return 0 -> 0.25 |
|---|---|---|
| heterogeneous packages | 131.8 -> **39.9** (−92) | 228.1 -> 199.4 (−29) |
| + heterogeneous agents | 152.6 -> **87.0** (−66) | 254.8 -> 231.4 (−23) |
| extreme | 168.6 -> **127.4** (−41) | 259.6 -> 241.9 (−18) |

We zeroed this knob back in 3.6 because it blocked early learning -- but that was *before*
potential shaping existed. It is free to re-enable and it widens the coordination gap the method is
supposed to exploit.

**What the gate cannot tell us, and why the retest is still worth running.** The gate scores
*scripted* policies, which do not adapt. `collision_penalty` makes over-assignment costly, and
over-assignment being free is precisely the reason content did not matter -- so the one thing that
might restore a content signal is also the one thing a scripted ceiling cannot measure. That is an
argument for running the content arms (`oracle` / `uniform_s` / `full`) on the coalition env **with
the collision tax on**, and against any further physics surgery.

### 3.21 The crew-size curve, what the episode limit really does, and the primitive we lack

Measured directly (`scratchpad/crewcurve.py`): steps for k agents to dribble one package 1.0 units
to the goal, closed-loop so they keep contact. Delivery triggers respawn, so the delivery counter
is the stopping signal, not distance.

| k | net force | steps | peak speed |
|---|---|---|---|
| **1** | **-0.79** | **201** | 0.111 |
| 2 | 1.21 | 107 | 0.133 |
| 3 | 3.21 | 83 | 0.288 |
| 4 | 5.21 | 62 | 0.266 |
| 6 | 9.21 | 44 | 0.393 |
| 12 | 21.21 | 39 | 0.449 |

**The k=1 row invalidates the premise the coalition task was built on.** Net force is *negative* --
below the friction threshold -- and the package still arrives. Coalitions were never physically
required by this environment, only faster (2 agents are 1.9x quicker than 1, not infinitely). 3.15
is corrected accordingly.

**What the episode limit does, measured, 128 episodes, homogeneous M=4:**

| episode limit | partition | swarm | dribble | partition / swarm |
|---|---|---|---|---|
| 100 | 0.84 | **0.94** | 0.67 | **0.89 (swarm wins)** |
| 130 | 1.23 | 1.19 | 1.08 | 1.03 |
| 150 | 1.51 | 1.36 | 1.27 | 1.11 |
| 200 | 2.18 | 1.74 | 1.84 | 1.25 |
| 300 | **3.08** | 2.44 | 2.69 | **1.26** |

**A tighter deadline helps swarming, not coalitions** -- the opposite of the natural intuition.
Parallelism is a *throughput* advantage and it has to compound to pay, so it needs a LONG horizon;
a short deadline rewards getting one package in as fast as possible, which is exactly what swarming
does. The advantage saturates around 1.26x by T=200, so our T=200 is already near the best this
lever gives, and T=100 (the original fast config) was actively inverting the result.

Throughput makes this exact: with crew size k you run `floor(N/k)` crews, so
`throughput(k) = floor(N/k) / t(k)`. Partition beats swarm iff the speedup from piling on is
smaller than the parallelism you gave up -- `t(k)/t(N) < N/k`. Since force adds linearly against a
fixed friction subtraction, `t ~ 1/sqrt(k)`, so the swarm speedup grows as `sqrt(N)` while
parallelism grows as `N`: **the coordination advantage scales as sqrt(N)**. That predicts a bigger
effect at N=12 than at N=6 -- the one scaling lever left that is grounded rather than hopeful.

**What the MARL literature uses instead, and the primitive we are missing.** SMAC is the standard
venue for this family (ROMA, RODE, LDSA, GoMARL all benchmark there). The mechanism that makes
grouping *necessary* in SMAC is **overkill**: damage dealt beyond what a kill requires is thrown
away. So group size has a genuine optimum -- too few agents kill too slowly, **too many waste
damage**. BiCNet names its grouping design as the reason it learns "focus fire without overkill",
with different groups assigned to different enemies.

That is precisely the primitive our task lacks, and it is the same conclusion 3.20 reached from the
other direction: **in our physics, over-assigning is free, so the payoff in group size is monotone
and only its minimum matters.** SMAC's payoff is non-monotone. No amount of mass, strength, packing
or deadline tuning creates a non-monotone payoff -- it needs a mechanism that *discards* surplus
contribution. `collision_penalty` is the only thing we have that does this, and it is a reward
term rather than physics.

**One loose end, flagged honestly.** 3.15 recorded `package_max_speed` as doing nothing because
"packages move at ~0.08 and useful caps sit far above". The table above shows that was a *mean*,
and peak speeds run to 0.45. A cap at 0.12 should therefore have bitten hard for k >= 3. Either
the kwarg was not reaching VMAS or the sweep was misread; the code was reverted, so I cannot settle
it from here. **A speed cap is the one physics route to a non-monotone payoff, and our negative
result on it should not be trusted without a re-test.**

### 3.22 package_max_speed WAS a bug, and the task-design search is exhausted [SUPERSEDED BY 3.23]

> **Do not act on this section.** Its conclusion -- that the speed cap does not buy
> coalitions and that task design is exhausted -- came from computing parallelism as
> `floor(N/k)` instead of `min(floor(N/k), M)`, which inflated solo play by 50%. Corrected
> in 3.23, the cap is the **strongest** lever found. The measurements below are sound; the
> conclusions drawn from them are not.

**`package_max_speed` works; 3.15's dead end was wrong.** Re-added it (VMAS `Landmark` takes
`max_speed`) and it caps exactly: cap 0.15 -> peak 0.1500, cap 0.10 -> peak 0.1000. It also does
what it was supposed to do -- time to deliver by crew size goes flat:

| crew | uncapped | cap 0.10 |
|---|---|---|
| 2 | 107 | 117 |
| 3 | 83 | 114 |
| 6 | 44 | **109** |
| 12 | 39 | **113** |

Surplus pushers are wasted from k=2 on. That is SMAC's overkill, reconstructed. 3.15 reported this
knob as inert because it justified the cap range with a *mean* speed of 0.08; peaks run to 0.45, so
the caps it tried were in the wrong regime.

**But the cap does not buy coalitions, because a lone agent still delivers (3.21).** With t(k) flat
above k=2, throughput `floor(N/k)/t(k)` is maximised at **k=1** under every cap tested. Two things
are needed and only one is solved:

* (a) k < k_min must FAIL -- not solved by force, since the threshold does not hold
* (b) k > k_min must buy nothing -- **solved by the cap**

**(a) via mass, and the two mechanisms turn out to conflict.** A heavier package does create a
floor, but through the *deadline* rather than through force: at mass 8.0 a lone agent never finishes
inside 400 steps, while two deliver in 263. Combine that with a cap, though, and the cap stops
binding -- heavy packages never get fast enough to reach it. **Mass creates the floor but leaves
over-assignment rewarded; the cap punishes over-assignment only where k=1 already works.** To get
both, the cap has to sit near the speed `k_min` itself achieves -- about 0.005/step at mass 8, some
20x below anything 3.15 tried.

**And the headline number did not survive contact with a real episode. I predicted 1.88x and
measured 1.19x.** The idealised throughput calculation put one package 1.0 units from the goal with
agents already adjacent. Real episodes pay for travel, for re-forming crews after respawn, and for
packages scattered across the arena:

| setting | partition | swarm | dribble | vs swarm | vs greedy |
|---|---|---|---|---|---|
| **current (mass 3, T=200)** | **2.18** | 1.74 | 1.84 | **1.25x** | 1.18x |
| mass 8, T=400, crew 2 | 2.02 | 1.70 | 1.59 | 1.19x | **1.27x** |
| mass 8, T=400, crew 3 | 1.95 | 1.70 | 1.59 | 1.15x | 1.23x |
| mass 8, T=200, crew 2 | 0.76 | 0.90 | 0.58 | **0.84x** | 1.31x |
| mass 12, T=400, crew 2 | 1.30 | 1.28 | 1.05 | 1.02x | 1.24x |

**The current task is still the best one we have against swarming.** Heavy packages trade a little
of that for a slightly better margin over *greedy* play, and they cost deliveries everywhere
(2.18 -> 2.02 -> 1.30), which means sparser reward -- exactly the trade that made N=12 unlearnable
in 3.10.

**A gate bug worth recording, because it is the same error twice.** Every heavy row first came back
with `partition == swarm` to three decimals. The gate derived crew size from `k*u > friction*mass`,
which gives 4 at mass 8, so `floor(6/4) = 1 crew` -- and one crew of everyone IS swarming. The gate
was still trusting the threshold 3.21 had just disproved. Fixed with an explicit `--crew` override
and a docstring saying why the derived value cannot be trusted.

**Where this leaves task design.** Four levers tried, all measured rather than argued:

| lever | result |
|---|---|
| heterogeneous mass / strength (3.20) | no effect; over-assigning is free |
| episode limit (3.21) | monotone, saturates at 1.26x by T=200 -- **shorter helps swarming** |
| speed cap (here) | works, but only where coalitions are not needed |
| package mass (here) | 1.19x measured against a predicted 1.88x, and costs deliveries |

**I am calling the task-design search done.** Nothing found beats the environment we already have,
the remaining untested lever (N=12/M=6, predicted ~1.4x from the sqrt(N) scaling in 3.21) carries
the known 3.10 learnability risk, and the deadline is 11 Dec with the report not started. The
honest framing for the report is that **this project measured why coalition structure fails to
matter in a cooperative-transport task, and bounded how much task design can change that** -- which
is a stronger contribution than a tuned win would have been.

### 3.23 CORRECTION to 3.22: the cap is the best lever we have, and I closed the search on an arithmetic error

**3.22 is wrong and this section supersedes it.** It concluded that `package_max_speed` "does not
buy coalitions" and that task design was exhausted. Both followed from a mistake in my own
arithmetic, not from the data.

**The error.** I computed how many crews can run in parallel as `floor(N/k)`. At N=6 with crew
size 1 that is **six crews** -- but there are only **M=4 packages**, and you cannot run six crews
against four packages. The term is `min(floor(N/k), M)`. Dropping `M` inflated solo play by 50%,
which is the entire reason "best crew size = 1" came out of every capped row.

Corrected, using the measured `t(k)`:

| crew | crews (M-capped) | uncapped throughput | capped 0.10 |
|---|---|---|---|
| 1 | 4 | 0.0199 | 0.0199 |
| **2** | **3** | **0.0280** | **0.0256** |
| 3 | 2 | 0.0241 | 0.0175 |
| 6 (swarm) | 1 | 0.0227 | **0.0092** |

Uncapped this predicts 1.23x, and the gate had already measured 1.25x -- **the corrected model
reproduces reality, which is how I know the original was wrong rather than merely different.**

**Measured, 128 episodes, crew 2 (the floor from 3.21, not the false force threshold):**

| episode limit | cap | partition | swarm | dribble | vs swarm | vs greedy |
|---|---|---|---|---|---|---|
| 200 | none | 2.18 | 1.74 | 1.84 | 1.25x | 1.19x |
| 200 | 0.10 | 2.04 | 1.35 | 1.62 | **1.51x** | 1.25x |
| 200 | 0.04 | 1.03 | 0.70 | 0.70 | 1.47x | 1.48x |
| 400 | none | 3.99 | 3.06 | 3.35 | 1.30x | 1.19x |
| **400** | **0.06** | **3.27** | 1.83 | 2.46 | **1.79x** | **1.33x** |

**The trade I had assumed does not exist.** T=400 with cap 0.06 beats the v1 task on *both* axes:
1.79x vs 1.25x coordination advantage AND 3.27 vs 2.18 deliveries. Caps below ~0.06 start hurting
everyone, so there is an interior optimum rather than "lower is better".

**Why the measured gain (1.3-1.8x) is below the idealised 2.79x, and what it implies.** The cap
only acts while agents are *pushing*. Estimating from the gate: a delivery takes ~275 steps, of
which ~94 is pushing. **About two thirds of every episode is travel and positioning**, where the
cap is irrelevant, so any push-phase mechanism is diluted roughly threefold.

That also answers "why is overkill weaker here than in SMAC". We *can* implement overkill and did:
capping speed means surplus pushers contribute exactly zero, which is the same economics as surplus
damage on a dying target. StarCraft units attack at range and continuously, so those economics hold
for a whole engagement; our agents must first walk to a precise spot behind a specific package.

**That diagnosis made a prediction, and it held.** If dilution is the problem, add a mechanism that
acts during the other two thirds. `collision_penalty` taxes crowding at all times:

| config | partition | swarm | dribble | **return, partition / dribble** |
|---|---|---|---|---|
| cap 0.06, coll 0 | 386.8 | 178.7 | 283.6 | 1.36x |
| cap 0.06, coll 0.05 | 375.6 | 135.0 | 258.7 | **1.45x** |
| cap 0.06, coll 0.25 | 330.8 | **-40.0** | 159.0 | **2.08x** |

At 0.25, swarming earns *negative* return -- worse than standing still.

**The number that may explain the whole project.** Return is what a learner optimises, and on the
task every result in 3.14-3.19 came from, coordinating pays a premium of just **1.16x**. A 16%
reward edge is plausibly too small to drive learning at all. If that is right, "membership content
does not matter" was never a fact about our method -- it was a fact about a task that barely paid
for the thing we were measuring. v2 pays 1.45x-2.08x.

**`configs/env/transport_coalition_v2.yaml`** (branch) is the result: N=6, M=4, T=400, cap 0.06,
collision set per run.

**Two things this does NOT establish, and the second is the one that killed Phase 1.** Everything
above is scripted policies. The gate measures the landscape *at* the optimum, never the path to it.
And `collision_penalty` 0.25 is **25x the value that broke 3.6**, where 0.01 cost -8 return per
episode and made "never touch a package" a local optimum epsilon-greedy could not escape. A
learnability probe (plain QMIX, 1M steps, four arms: v1, cap only, cap+0.05, cap+0.25) is running
before any ladder is considered.

**Process note, because it is the same failure twice.** 3.15 dismissed `max_speed` by choosing cap
values from a *mean* package speed of 0.08 when peaks reach 0.45. I repeated that dismissal this
session and added a second error on top, then recommended closing the search on the strength of
both. The gate is cheap precisely so that claims like this get measured instead of reasoned about;
it only helped once I stopped arguing from the physics and ran it.

## 4. What I changed in your files

Six edits, all minimal. Flagging each so nothing is a surprise:

| File | Change | Why |
|---|---|---|
| `src/dc/envs/transport.py` | `torch.stack(gt[:-1], dim=1)` → `torch.stack(gt, dim=1)` | Forced by the question-8 contract change you proposed; your rollout already computed the T+1 labels |
| `src/dc/mixers/vast.py` | `forward` gains `gt=None, mask=None` (ignored); docstring updated | CoalitionMix forwards both to its provider, so every mixer takes the same call |
| `tests/test_providers.py` | `_inputs` passes `gt=batch["gt_coalitions"][:, :-1]` | gt is T+1 now, so it has to be aligned with `p` |
| `tests/test_providers.py` | two `NearestPackageProvider(offset_sign=-1)` → default | `fake.py` now stores `package - agent` (question 11). `test_nearest_honours_the_offset_sign_convention` builds its own `x` and was left alone |

**Sixth edit, `src/dc/analysis/aggregate.py::null_result_table`** -- this one changes a
*conclusion* your code prints, so it needs your eyes.

`figures/grid/null_result.md` was reporting, for our finished N=6 study:

> `mean_diff 32, ci [11.7, 56.4]` -- "Environment problem: QMIX does not learn. Tune physics,
> shaping or curriculum."

Both halves were wrong, for two independent reasons:

1. **`min_delivered = 0.5` is an absolute package count tuned for N=12/M=4** (scripted ceiling
   2.88). At N=6 the ceiling is 0.75, so our QMIX at 0.225 is **30% of what a competent scripted
   policy manages** and beats VDN significantly (+0.215, 5/5 seeds). It learns. The threshold
   called it dead purely because 0.225 < 0.5.
2. **The CI compared arms with different training budgets.** We resumed `full` and `poscluster`
   to 3M while `qmix` and `detached` stayed at 2M, so that "significant" `[11.7, 56.4]` is 50%
   more compute, not a method effect (Section 3.16).

Changes, both backward compatible:

* new `ceiling=` / `min_delivered_frac=` (default 0.25) for a scale-free "does QMIX learn?" test;
  the old absolute `min_delivered` still applies when `ceiling` is None, so existing callers are
  unaffected.
* new `budget_skew()` helper, and the table now **refuses to read any row whose arms differ by
  more than 5% in final `env_step`**, printing `UNEQUAL BUDGETS (32% spread...)` instead of a
  confident reading. `scripts/ladder_report.py` has the same guard.

Three regression tests added to `tests/test_analysis.py` (40 pass). **Worth deciding together:
should `make_figures.py` take a `--ceiling` so the scale-free test is the default?** I did not
wire it, because picking the ceiling per team size is a judgement call that belongs with you --
ours came from `scripts/heuristic_ceiling.py` (0.75 at N=6, 2.88 at N=12).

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

### 5.4 Push `configs/env/transport_n12.yaml` and `transport_n24.yaml`

They are not in the repo. `akhil.md` §2 lists them as yours, but `git check-ignore` says the
inherited Python `.gitignore` has a bare `env/` rule (meant for virtualenvs) that silently swallows
`configs/env/`, so `git add` skipped them. Nothing warned you.

This matters more than a missing file, because `transport.py`'s defaults are the placeholders your
own probe ruled out — `package_mass=50.0`, `agent_u_multiplier=0.6`, `package_friction=None`. Anyone
constructing `TransportEnv(spec)` today gets the physics you proved cannot work, with no error. Your
Set 2 result currently exists only on your Mac.

I will negate the ignore rule on my side. If you push the two files after that, they land; otherwise
I will reconstruct them from your §4.2 (`u=2.0`, `mass=3.0`, `friction=0.93`, plus the per-env
`state_dim`) and you can check them.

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

- **Written:** the whole of Sets 1-4 on my side. Baselines (`qmix.py`, `vdn.py`, `flat.py`), the
  training system (`rnn_agent.py`, `envs/stub.py`, `train/*`, `scripts/train.py`,
  `scripts/benchmark.py`), and **the method**: `membership/graph_net.py`,
  `mixers/coalition_mix.py`, `losses/structure.py`, plus `configs/algo/{qmix,vdn,full,detached}.yaml`.
- **Validated:** all seven `Architecture.md` Section 10 unit tests pass, in
  `tests/test_coalition_mix.py` (20 tests). They need no environment, so the method is verified
  independently of Sync A. End to end on the stub, `full` logs `grad_gnn_td = 0.0167` while
  `detached` logs nothing -- the TD gradient reaches the memberships in one variant and not the
  other, which is the experiment.
- **Also added:** TD(lambda) returns (`EXPERIMENT_PLAN.md` Section 2 asked for it and I had
  skipped it), checkpoint/resume, and `--set` config overrides for sweeps.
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
- **Training loop:** the agent network, episode replay, schedules, the Double-Q target (no
  `(1 - done)`), the metrics writer, a steppable stub env, the loop and `scripts/train.py`, with 22
  tests (§3.5). A 6400-step run goes end to end and its records flow through Akhil's evaluator and
  analysis loader. Lowered `buffer_episodes` from 5000 to 1000 after costing the memory. New ask:
  push the env physics configs (§5.4). Remaining before Sync A: those configs, then QMIX on real
  VMAS at N=12.
- **Sync A attempt 1 — FAILED, cause identified (§3.6):** fixed the `.gitignore` rule and
  reconstructed both env configs; wired `delivered_mask` through (and fixed deliveries being pooled
  across parallel envs); fixed the update-to-data ratio, which was one gradient step per collection
  round and would have been ~20 updates in a 500k run at 128 envs; added `scripts/benchmark.py`
  (627 env steps/s at N=12, so 500k steps is ~13 min). Then ran QMIX for 512k steps: it did not
  learn, because under the current reward constants **doing nothing is optimal**. The training loop
  is exonerated (TD loss converged; the scripted policy reaches 87.8% contact). Reward retune
  proposed in §3.6, pending Akhil.
- **Ceiling + reward theory (§3.8, §3.9):** ported VMAS's dribble heuristic to our discrete actions
  (`scripts/heuristic_ceiling.py`): it delivers 2.38 of 4 packages per episode, so the environment
  is solvable and Akhil's physics are fine. Corrected §3.6 — the reward was never inverted;
  competent play wins in every config, and only the *intermediate* behaviour exploration can reach
  is punished. Replaced my clipped-shaping proposal with extending the shaping potential, which
  keeps Ng et al.'s policy-invariance guarantee; clipping would have created a farmable cycle that
  respawn makes attractive.
- **Method implemented (Sets 3-4):** `graph_net.py` (fixed affinity + message passing over it,
  reading `sg(h)`), `coalition_mix.py` (pooling, one shared monotone `g` with the `-g(0)` offset,
  the `g_bg` background head, `detach` covering everything downstream of `S`), and
  `losses/structure.py` (cut, cap, sharpness, temporal, all masked and all on the un-detached `S`).
  20 unit tests covering monotonicity, the detach ablation, slot permutation invariance, empty
  slots, background gradient, the cut loss recovering planted partitions, and `sg(h)`. Wired the
  structure losses and the `grad_gnn_td` saturation diagnostic into the loop. 237 tests passing.
- **Sections 3.15 and 3.18 restored to `main`:** both were written on the `env-coalition` branch
  and so were missing here, which left 3.19 and the summary table in 3.14 citing a 3.18 that no
  reader could open. Akhil spotted the gap in the numbering. The two sections are now on `main`;
  the **code stays on the branch** pending a decision, and the box under 3.15 lists exactly what
  that branch contains and how to read it without checking it out.
- **Crew curve and the episode-limit sweep (3.21):** measured t(k) and found k=1 delivers, which
  invalidates the force threshold the coalition task was built on; measured that shorter deadlines
  favour *swarming*, not coalitions; derived that the coordination advantage scales as sqrt(N); and
  identified SMAC's **overkill** as the non-monotone primitive our physics lacks. Flagged the
  `package_max_speed` negative result as untrustworthy.
- **max_speed retest and the end of the task search (3.22):** `package_max_speed` works and 3.15's
  dead end was a bad cap range; it flattens t(k) from k=2 on, which is the overkill analogue. It
  still does not buy coalitions, because a lone agent delivers, and the mass that fixes that stops
  the cap binding. Heavy packages measured 1.19x against a predicted 1.88x. Four levers tried,
  none beats the current environment. Task-design search closed.
- **3.23 corrects 3.22:** the speed cap is the strongest lever found, not a dead end. 3.22's
  conclusion rested on computing parallelism as `floor(N/k)` instead of `min(floor(N/k), M)`.
  Corrected, T=400 with cap 0.06 beats the v1 task on coordination advantage (1.79x vs 1.25x) AND
  on deliveries (3.27 vs 2.18). Adding `collision_penalty` covers the ~66% of an episode the cap
  cannot reach, taking the RETURN edge for coordinating from 1.16x to 1.45-2.08x. A four-arm
  learnability probe is running.

### 3.24 CORRECTION to 3.20: the gate could not see package mass, so it never tested it

Two stacked bugs in `coalition_gate.py`, both of which made `assign` identical to `partition`
and so guaranteed the answer "heterogeneity does not pay" regardless of the physics.

**Bug 1 -- `--crew` hardcoded the contrast away.** The `--crew` branch added in 3.21 (to replace
the force threshold that 3.21 had just disproved) ended with `_fill(..., blind=True)`, ignoring
the `blind` argument it was passed. Every run using `--crew` compared `partition` against itself.

**Bug 2 -- the deeper one. `blind` never referred to mass.** Inside `_fill` it controlled exactly
one expression:

    gain = torch.full((E,), U) if blind else SVEC[a]

`U` is the mean agent strength and `SVEC[a]` is agent *a*'s own strength. **When all agents are
equally strong these are the same number**, so `blind` was a no-op and `assign` was byte-identical
to `partition`. Package mass entered both policies identically, through `req`. The gate's
"mass-aware vs mass-blind" contrast was really strength-aware vs strength-blind.

So `gate_hetpkg.txt` -- masses `[2,3,4,5]`, strengths all `2.0` -- was structurally incapable of
showing an effect. Its `+0.00` was a tautology. Only `gate_hetboth.txt`, which varied strengths,
measured anything real (-0.07).

**This is the third time the crew-size machinery has produced a false conclusion** (3.21 trusted
the force threshold; 3.22 mis-stated parallelism as `floor(N/k)`; now this). The common thread is
that each time the *control* was never checked against a case where it had to differ. The fix
carries its own check: with homogeneous masses `assign - partition` must be exactly `+0.00`, and
that row is now printed on every run.

**Fixed, a mass-blind policy assumes every package weighs the fleet average.** Re-measured,
N=6, M=4, cap 0.06, T=400, 128 episodes:

| masses | assign - partition (count) | assign - partition (MASS) |
|---|---|---|
| 3, 3, 3, 3 (control) | +0.00 | +0.00 |
| 1.5, 1.5, 6, 6 | -0.06 | -0.83 |
| 1, 1, 8, 8 | -0.35 | **+0.25** |

**Mass heterogeneity alone still does not pay, but for a reason worth recording.** Under a
COUNT-based reward a heavy package is a *trap*: it is worth the same +1 as a light one for ~3x the
agent-seconds, so the mass-blind policy wins by accidentally refusing to over-invest in it. The
mass-weighted column flips the sign at `[1,1,8,8]`, confirming the reward definition -- not the
physics -- decides which policy is better. But `+0.25` on a base of ~10 is **2.5%**, against
partition-beats-swarm at 50%. Mass-weighted reward is **necessary and not sufficient**.

What is missing is a HARD constraint. With kinetic-only friction (3.21) a wrong-sized crew is
merely slower, never wrong, so every assignment eventually works. That is 3.25.

### 3.25 v3: static friction makes a wrong-sized crew useless, and membership content finally pays

**The knob.** VMAS `linear_friction` is kinetic only -- it opposes motion but never a body at
rest. That is the root cause of 3.21's finding that a lone agent creeps a heavy package home at
0.005/step. Real static friction requires applied force to exceed a breakaway value before
anything moves at all; with equal-strength agents applied force is proportional to crew size, so
**stiction is exactly a minimum crew**. `package_stiction_crew` (scalar or per-package, default
`None` = off, so every existing config is untouched; 295 tests pass) freezes a package whose
contact crew is below its threshold.

**Implementation note, and a bug worth remembering.** The freeze restores position *and* velocity
from a pre-step snapshot, because the integrator has already advanced the position by the time the
crew can be counted. The first version reverted unconditionally, which put a just-delivered
package back ON the goal after `_respawn` had moved it away -- so it re-delivered every step,
producing **365 deliveries per 400-step episode**. The guard excludes packages delivered this
step, and `test_stiction.py` locks it.

**The screen.** Scripted gate, N=6, M=4, cap 0.06, T=400, 128 episodes, mass-weighted payoff:

| breakaway crews | assign | partition | swarm | assign/partition | assign/swarm |
|---|---|---|---|---|---|
| 2,2,2,2 (homogeneous control) | 8.55 | 8.55 | 5.60 | **1.00x** | 1.53x |
| 1,1,3,3 | 5.93 | 2.41 | 5.24 | 2.46x | 1.13x |
| **1,2,3,3** | **7.03** | **2.96** | 5.84 | **2.38x** | 1.20x |
| 2,2,3,3 | 5.21 | 3.96 | 6.57 | 1.32x | 0.79x |
| 2,2,2,3 | 6.96 | 6.52 | 6.26 | 1.07x | 1.11x |
| 1,1,2,4 | 4.93 | 4.82 | 4.38 | 1.02x | 1.13x |

**`[1,2,3,3]` is the first task in this project where forming the RIGHT coalition beats forming
ANY coalition: 2.38x, against v2's 1.00x.** The requirements sum to 9 against N=6, so they do not
fit and *no uniform crew size works* -- pick 2 and the two heavy packages never move; pick 3 and
only two packages get served. A constant membership matrix cannot express `[1,2,3,3]`, which is
precisely the content `uniform_s` was built to fake and could always fake before.

**Two honest caveats.**

1. **The swarm margin is weak (1.20x, against v2's 1.79x).** Stiction *helps* swarming: six agents
   exceed any single threshold, so a swarm never gets stuck, while a blind split strands agents on
   packages that can never move. Tightening the cap does not fix it (0.04 -> 1.18x, 0.03 -> 1.14x,
   0.02 -> 1.01x); it just scales everything down. v3 trades coordination-vs-swarm margin for
   membership-content margin.
2. **Part of the 2.38x is the blind baseline choosing a bad uniform size**, not pure membership
   content. That is arguably the point -- with heterogeneous requirements no uniform size exists,
   which is what "content matters" means -- but it should be stated rather than glossed.

**Learnability is unproven.** 3.6 found `collision_penalty` 0.01 alone made "never touch a
package" an inescapable local optimum. Stiction is a harder wall: early random play may deliver
literally zero and give no gradient at all. `configs/env/transport_coalition_v3.yaml` is a PROBE
until a qmix run shows it climbs off the floor.

### 3.26 The v2 ladder: membership CONTENT does not matter, but the architecture is worth ~2x

Four arms on v2 (cap 0.06, collision 0, seed 0), budget-matched against the QMIX reference
(`probe_v2/cap`). `oracle` and `uniform_s` were stopped once plateaued; `full` and `detached`
were still climbing when the window closed, so their asymptote is NOT established.

| arm | deliveries | where |
|---|---|---|
| `uniform_s` (constant S) | 3.2 - 3.9 | plateau from ~1.4M |
| `oracle` (ground truth S) | 3.3 - 3.9 | plateau from ~1.4M |
| `detached` | 3.05 | still rising at 1.56M |
| `full` | 2.55 | still rising at 1.51M |
| qmix (flat) | 3.31 | plateau from ~2.9M |

**Two results, pulling opposite ways.**

1. **The null replicates, with the strongest control yet.** `oracle` is the UPPER BOUND on what any
   membership provider can extract, and it matches `uniform_s` -- a matrix with literally no
   information -- to within eval noise (they swapped rank twice: 0.80/1.44, 3.34/3.58, 3.78/3.42,
   3.86/3.39). Since even ground truth cannot beat a constant, this is a property of **the task**,
   not of our learning. 3.17's result was not a failure of CoalitionMix.
2. **The CoalitionMix architecture is a real sample-efficiency win, and it is not about
   coalitions.** Both fixed-membership arms reach the scripted ceiling by ~1.4M; flat QMIX needs
   ~2.9M. That is ~2x, from the per-slot nonlinearity and the extra mixer capacity, with the
   membership held constant.

**RESOLVED (the arms were left running past the window).** `full` and `detached` did reach the
plateau, and it is the SAME plateau: `full` 3.42 at 2.02M, `detached` 3.53 at 2.12M, against
`oracle` 3.3-3.9 and `uniform_s` 3.2-3.9. So the earlier deficit was a lag, not an asymptotic gap,
exactly as `oracle`'s own lag had been. The clean statement is:

> **All four membership variants converge to the same ceiling. Only flat QMIX is slower. The
> entire gain is architectural, and none of it is about coalitions.**

Note what this costs: at 1.5M the ranking was `oracle` > `uniform_s` > `detached` > `full`, and
reading it there would have produced a confident, wrong conclusion -- the third time in this
project (3.21, 3.22, 3.24) that an early or unchecked read gave a false answer.

**Remaining caveat.** Single seed throughout. The convergence is clear enough to survive that, but
the ~2x architectural claim needs seeds before it goes in a report.

**ADDENDUM: the 4M completion, and the surviving record.** `full` and `detached` both ran to
completion (`done: 4019200 env steps`, 10h15m and 10h7m). `oracle` and `uniform_s`, resumed
from checkpoints after being stopped at ~1.7M, reached 3.48M and 3.53M before the 2026-12-06
reboot (3.32). **The raw metrics.csv and checkpoints for all four were in `/tmp` and are gone.**
The committed `experiments/coalition_env/{full,detached}_n6_s0/metrics.csv` on `env-coalition`
stop at **1,510,400** steps -- that is the budget-matched snapshot, not the completed run. So
the numbers below are the only surviving record of the 4M result.

Mean of the last 4 evaluations:

| arm | @1.66M (budget-matched) | final step | final |
|---|---|---|---|
| `oracle` (ground truth S) | 3.50 (ret 445) | 3,480,000 | 3.92 - 4.11 |
| `uniform_s` (constant S) | 3.30 (ret 381) | 3,530,000 | 3.78 - 4.08 |
| `full` (learned, TD) | 2.70 (ret 383) | **4,019,200** | 3.58 (ret 439) |
| `detached` (learned, sg) | 3.23 (ret 402) | **4,019,200** | 4.08 (ret 471) |

Two things this changes in how the section above should be read.

1. **The conclusion is unchanged and slightly firmer.** At the matched budget `full` is the
   SLOWEST arm (2.70); run to completion it lands with the others. All four sit in 3.58-4.11.
   Ground truth still does not beat the constant matrix.
2. **CORRECTION to an earlier reading in this section.** Deliveries are NOT capped at 4.
   Packages respawn, so a package can be delivered repeatedly within an episode -- `oracle`
   read 4.11 and `uniform_s` 4.08, both above M. Earlier commentary treating ~3.9 as "a
   rounding error from a perfect episode" and the oscillation as noise against a hard ceiling
   was wrong. These are THROUGHPUT numbers, not completion rates. The shared plateau is a
   genuine plateau rather than four arms clipped at a cap, but it also means the `full` 3.58 /
   `detached` 4.08 spread is not cap-compressed and cannot be dismissed on that basis. It is
   still inside each arm's own oscillation band at n = 1, which is the honest reason to not
   read anything into it.

### 3.27 v3 is saturated by flat QMIX under a COUNT reward; the mass-weighted reward is required

v3 qmix ran the full 4M: **last-5 mean 2.10, plateaued** (2.38 1.75 2.44 2.19 2.12 2.25 2.00 1.94).
The scripted `assign` ceiling for the same config is **2.21 deliveries**. Flat QMIX is therefore at
**95% of the ceiling** -- v3, as configured, is saturated exactly the way v2 was.

The reason is the one 3.24 measured and 3.25 flagged as "the obvious next lever". The whole
coalition signal is in the MASS column, not the COUNT column:

| v3 payoff | assign | partition | ratio |
|---|---|---|---|
| count deliveries | 2.21 | 1.40 | 1.58x |
| **mass delivered** | **7.03** | **2.96** | **2.38x** |

Under a count reward a heavy package is worth the same +1 as a light one for ~3x the agent-seconds,
so the best count-policy ignores it -- and the structure that stiction creates goes unrewarded.
`delivery_bonus_mass_scaled` (default off, normalised by the mean mass so uniform-mass configs are
bit-identical) pays per unit mass instead.

**But the flag alone does almost nothing, and that is worth recording.** At the current
`delivery_bonus: 25` against `shaping_factor: 100`, the bonus is only ~19% of the return, so
mass-weighting it moves the assign-over-blind RETURN ratio from 1.71x to just 1.83x. The bonus has
to be raised for the signal to reach the learner:

| delivery_bonus | shaping_factor | reward | assign/partition | assign/swarm |
|---|---|---|---|---|
| 25 | 100 | count | 1.71x | 1.81x |
| 25 | 100 | mass | 1.83x | 1.79x |
| 150 | 100 | mass | 2.05x | 1.45x |
| 150 | 20 | mass | **2.24x** | 1.25x |

There is a trade-off along that column: everything that sharpens the membership-content signal
blunts the coordination-vs-swarm signal, because six agents always clear any single breakaway
threshold while a split risks stranding a crew. `150 / 100 / mass` (2.05x and 1.45x) is the
balanced point and is what a v4 should use. **None of this is trained yet.**

**ADDENDUM: extending the bonus sweep downward, and what it exposes about the gate.** Measured
on the v4 config (`--cap 0.06`, 128 episodes, mass reward, shaping 100):

| bonus | assign | partition | swarm | assign/partition | assign/swarm | bonus share of return |
|---|---|---|---|---|---|---|
| 50 | 339.2 | 179.2 | 203.8 | 1.89x | 1.66x | 31% |
| 75 | 391.3 | 201.1 | 247.0 | 1.95x | 1.58x | 40% |
| 100 | 443.4 | 223.1 | 290.3 | 1.99x | 1.53x | 47% |
| 150 | 547.6 | 267.0 | 376.7 | **2.05x** | 1.45x | 57% |

Every row has IDENTICAL physics -- same deliveries, same `assign - partition` in both count and
mass, same `partition/swarm`. The returns fit `base + bonus x 2.08` with `base ~= 235.4` across
all four. That is the gate's scripted policies not reacting to the reward at all: they are
fixed heuristics, so the bonus only re-weights behaviour already chosen.

Two consequences, one methodological and one a caution about 3.27's own choice.

1. **The gate cannot screen reward parameters.** It measures TASK STRUCTURE. Any reward knob --
   bonus, shaping, decay -- can only rescale the score of policies that were going to act the
   same way regardless. Reward tuning can only be settled by training. (3.31 hit this again
   with `--decay`, which produced byte-identical behaviour.)
2. **The ratio table alone would have chosen a LOWER bonus.** Taking both ratios together, 50
   (1.89x / 1.66x) is better balanced than 150 (2.05x / 1.45x), and the bonus-25 row above
   (1.83x / 1.79x) better still. The case for 150 rests entirely on the last column -- the
   delivery term's SHARE of return -- on the argument that a contrast the learner cannot
   perceive is worth nothing. That argument still looks right, but it is a different criterion
   from the one the table ranks, and the two point opposite ways. Worth stating plainly rather
   than discovering later.


**ADDENDUM: what the v4 training run actually did before it was lost.** The flat-QMIX probe on
v4 (seed 0, 64 envs, 4M budget) reached 3.17M before the 2026-12-06 reboot (3.32). Its outputs
were in `/tmp` and are gone; this is the surviving record, budget-matched against the v3 probe:

| step | v3 (bonus 25, COUNT) | v4 (bonus 150, MASS) |
|---|---|---|
| 0.5M | 0.00 deliv / ret -6 | 0.19 / +35 |
| 1.0M | 0.12 / +66 | 0.19 / +78 |
| 1.1M | 0.12 / +69 | **0.44 / +86** |
| 1.5M | 0.50 / +91 | 0.19 / +69 |
| 1.7M | **1.19 / +130** | 0.00 / +11 |
| 1.9M | 0.88 / +164 | 0.12 / +38 |
| 2.2M - 3.0M | (climbing to ~2.1) | 0.05 - 0.15, ret 22 - 56 |
| 3.17M | - | 0.24 / +73 |

**v4 went backwards exactly where v3 took off.** Return standard deviation FELL alongside the
mean (110 -> 74 -> 53), so this is not divergence: the value function is not blowing up, the
policy is settling into doing less. That is the signature of the passive local optimum (3.6),
not instability.

**This is unattributable as it stands, which is a design error in v4.** v4 changed TWO things
from v3 at once -- bonus 25 -> 150 AND count -> mass -- so a collapse cannot be assigned to
either. Nor can it be separated from seed variance: n = 1, and the two runs are not paired in
any meaningful sense since a different reward scale produces a different trajectory from the
same seed. The fix is the 2x2 (`experiments/v4_2x2/`): `b150_mass` (the lost reference),
`b150_count` (magnitude alone), `b25_mass` (weighting alone), against v3 as the `b25_count`
corner.

**This also gates v5.** v5 (3.29) is specified with bonus 150 + mass reward. If that PAIR is
what breaks learning, v5 inherits the defect before it starts, and the 2x2 is the cheapest way
to find out -- hours rather than the days a v5 ladder would cost.

### 3.28 Heterogeneous agent strengths RELIEVE the scarcity that v4's structure depends on

v4 is now built (`configs/env/transport_coalition_v4.yaml` on `env-coalition`: v3 plus
`delivery_bonus: 150` and `delivery_bonus_mass_scaled: true`) and a flat-QMIX learnability
probe is running. Separately I screened the obvious "next harder task" on the gate before
writing any environment code, and it failed. Recording it so nobody spends a day building it.

**The proposal.** Every task through v4 has identical agents, so *which* agents form a crew
is free by symmetry: `S` only ever has to encode group SIZES, never group IDENTITIES. v2
needed only "three groups of two" (a constant matrix gets that free, which is 3.26's null);
v3/v4 add "sizes 1/2/3/3". Giving agents different strengths and making the breakaway a FORCE
threshold instead of a head count looked like the way to make identity matter.

**Measured, four configurations, all negative.** Gate on the v4 config, `--cap 0.06`,
`--collision 0.0`, 128 episodes, mass reward, bonus 150 / shaping 100:

| strengths | mean | total | assign | partition | assign-partition (MASS) | assign/swarm |
|---|---|---|---|---|---|---|
| `[2,2,2,2,2,2]` (v4) | 2.00 | 12 | 547.6 | 267.0 | **+4.07** | 1.45x |
| `[1,1,1,2,2,3]` | 1.67 | 10 | 633.5 | 636.0 | +0.21 | 1.46x |
| `[1,1,2,2,3,3]` | 2.00 | 12 | 723.4 | 728.6 | -0.14 | 1.55x |
| `[1,1,1,1,4,4]` | 2.00 | 12 | 531.8 | 533.3 | -0.22 | 1.35x |

Rows 1 and 4 are a matched control: same mean strength, same total force, same masses, and the
ONLY difference is spread. The contrast still collapses from +4.07 to -0.22, so this is not an
artifact of handing the fleet more total capacity. **Spread alone is sufficient to destroy the
structure.**

**Why, and the design rule to keep.** What generates v4's structure is SCARCITY, not variety.
Crew demand is `[1,2,3,3]`, summing to 9 against N=6, so the full set is infeasible: you must
choose a subset and send exactly the right number, and a wrong-sized crew wastes everything.
Against a force threshold a strong agent is worth more than its head count -- under
`[1,1,1,1,4,4]`, `{4,1} = 5 > 0.93*4.5` moves a heavy package with TWO bodies instead of three,
and the best allocation becomes `{4,1} {4,1} {1,1}`, which delivers all four packages with
exactly six agents. Demand falls to meet supply, the task becomes feasible, and there is
nothing left to allocate well. The `partition` column shows it directly: 267 -> 533, i.e. the
BLIND policy is what improves.

> **Rule.** Any spread in agent strength raises the fleet's effective capacity at fixed total
> force. Heterogeneity is a scarcity-RELIEF mechanism, and scarcity is the thing that makes
> membership content pay. The two work against each other. Do not reach for heterogeneous
> agents to make a task harder.

**Two caveats.** (1) The gate sums strengths (`gain = SVEC[a]`) but the ENV counts heads
(`crew = (labels == (k+1)).sum(dim=-1)`, transport.py:638), so these rows describe a
force-threshold environment that does not exist. That is the point -- the gate screened it in
about ten minutes and no env code was written. Contrast v3, where stiction, a config and ten
tests were built before the reward turned out to make all of it irrelevant (3.27).
(2) `assign` is a scripted heuristic, so a negative `assign - partition` strictly means "this
planner loses to that planner", not "no policy could exploit this". The matched A/D control and
the feasibility arithmetic are what make the causal story credible, not the sign alone.

**What this leaves for a v5 if v4 saturates.** Not heterogeneity. The remaining axis that
preserves scarcity is PRECEDENCE or DEADLINES -- package B undeliverable until A clears a
corridor, or staggered expiry times -- which forces crews to dissolve and re-form mid-episode.
It is also the only proposal that exercises the "Dyna" in DynaCoalition: in v2/v3/v4 the correct
assignment is fixed at reset, so nothing has ever required `S` to CHANGE during an episode.

**Replication note.** The gate takes the speed cap as its own `--cap` flag and does NOT read
`package_max_speed` from the env config. A first pass without it printed `cap=none` and showed
`assign/swarm = 0.94x` on v4 -- the uncapped swarm rushes packages and the margin vanishes.
With `--cap 0.06` the sweep in 3.27 reproduces exactly (2.05x / 1.45x). Always pass `--cap`.

### 3.29 v5 PROPOSAL: finite package set, no respawn, time-decayed mass reward

**STATUS: PROPOSAL. Nothing below is measured.** Abhishek's design, written up so the gate
work can start. The gate must screen it before any env code is written -- that is the 3.28
discipline, and the v3 counter-example (3.25 -> 3.27) is why.

**Why this design and not heterogeneous agents.** 3.28 established the rule: SCARCITY is what
makes membership content pay, and anything that relieves scarcity kills the contrast. Respawn
is a scarcity valve. Because a fresh package always appears, "go to the nearest package" is a
COMPLETE strategy that never pays a price for ignoring anything, so the team is never obliged
to serve a specific package. Remove respawn and ignoring a package forfeits its reward
permanently. Note the mechanism precisely: `_respawn` places uniformly over the whole arena
(`spawn_radius is None` in every config we run), NOT near the goal, and initial placement is
uniform too -- so all packages share a distance distribution and the 42/27/14/17 per-package
split measured on v3 is driven by MASS, not by travel. Respawn removes the OBLIGATION, not the
distance.

**The second thing it buys, which no previous task has.** With M > what N can serve at once and
no respawn, the team must SEQUENCE: form a crew, deliver, dissolve, re-form on the next
package. This is the first task in the project where the correct `S` must CHANGE within an
episode. In v2/v3/v4 the correct assignment is fixed at reset, which is why nothing so far has
exercised the "Dyna" in DynaCoalition. It gets there with no new physics, unlike the
precedence/corridor idea, which needs a new mechanism.

#### Env changes (four, all in transport.py)

1. **`package_respawn: bool = True`.** When false, a delivered package leaves play. VMAS cannot
   delete entities mid-episode, so: keep `active_mask` (E,M); on delivery set active=False, park
   the body outside the arena, zero its velocity. Delivery detection, `gt_coalitions` contact
   and the nearest-k observation must all consult `active_mask`. `delivered_total` then caps at M.

2. **Shaping must drop the inactive term, and re-baseline.** `Phi = -shaping_factor * sum_k
   dist(pkg_k, goal)` (post_step, line ~388). Parking a package is a teleport, so without a
   re-baseline the next step pays `self.shaping - g*new_shaping` on a body that jumped -- a huge
   spurious term. The existing code already handles the respawn case at line 450
   (`self.shaping = torch.where(delivered, newdist, self.shaping)`) and the agent analogue at
   418; v5 needs the same for removal, PLUS zeroing inactive entries in both `shaping` and
   `self.shaping` so the term contributes exactly 0 forever after. With `shaping_gamma < 1` a
   frozen-but-nonzero term drips `(1-g)*shaping_k` every step, which is why zeroing is required
   rather than freezing. **This is the trap to test first.**

3. **Time-decayed, mass-scaled bonus.** Reward for delivering package k at step t:
   `B * (m_k / mean_m) * d(t)`, `d(t) = f + (1-f) * (1 - t/T)`.
   The floor `f` matters: with `f = 0` a late delivery is worth ~nothing and abandoning the
   awkward package becomes optimal again -- which recreates the exact pathology the design is
   meant to remove. Start at `f = 0.4` and screen `f` on the gate.

4. **No early termination.** Once all M are delivered the rest of the episode is dead time.
   Terminating early is NOT free: `loop.py:158` sets `batch["mask"] = torch.ones_like(...)`, so
   the training loop has no variable-length-episode support and would need changing. Accept the
   wasted steps for v5-v1; the time decay already penalises slowness. Revisit only if the waste
   is measured to matter.

#### Config sketch

`N = 6`, `M = 6`, masses `[1.5, 1.5, 3.0, 3.0, 4.5, 4.5]`. With `agent_u_multiplier: 2.0` and
`package_friction: 0.93`, crews are `ceil(0.93*m/2) = [1,1,2,2,3,3]`, demand **12 against a
supply of 6 -- 2x oversubscribed**, versus v4's 9-vs-6 (1.5x). Keep `delivery_bonus: 150`,
`shaping_factor: 100`, `delivery_bonus_mass_scaled: true`, `collision_penalty: 0.0`,
`package_max_speed: 0.06`, stiction crews `[1,1,2,2,3,3]`.

Two knock-on changes: `state_dim = 4N + 4M + 2 = 50`, and `k_slots` must be >= M so `oracle`
can give every package its own slot, i.e. **7 columns, up from 6**. More slots means more mixer
heads; whether that alone shifts results is a confound to control, so re-run a v4 arm at
`k_slots: 7` if v5 and v4 are ever compared directly. Episode limit probably needs 600, not
400, since six packages must be done serially -- but longer episodes cost env-steps linearly,
so screen the makespan on the gate and set T from it rather than guessing.

#### Gate changes (scripts/coalition_gate.py)

1. **`--no-respawn`** -- drop delivered packages from the target set instead of re-targeting them.
2. **`--decay FLOOR`** -- apply `d(t)` to the bonus so the policies are scored on the real reward.
3. **`assign` must become a SCHEDULER.** Today it picks an affordable subset ONCE
   (`_targets`/`_fill`). Under no-respawn that is wrong: after a crew finishes, the agents are
   free and must be re-planned onto what remains. Without this change `assign` is not the
   ceiling and the whole comparison is invalid.
4. **New baseline `serial`** -- all six agents on one package at a time, heaviest-first and
   nearest-first variants. Under a decayed reward this may well be strong, and it is the honest
   floor for "does splitting beat not splitting". `swarm` is not a substitute: it is
   nearest-to-goal serially and does not consider mass.
5. **New metrics.** Delivery COUNT saturates at M and stops discriminating, so report
   `completion` (fraction of M delivered) and `makespan` (step of the last delivery).
6. Keep the homogeneous control row from 3.24 that must read `+0.00`.

#### What the gate can and cannot settle

CAN: whether `assign - partition` survives at 2x oversubscription; whether `serial` beats
splitting under decay (if it does, the design is dead and costs nothing); the right `f` and `T`;
whether heterogeneous strengths -- rejected in 3.28 at v4's scarcity level -- behave differently
at 2x, which is a genuinely open question since the premise changed.

CANNOT: whether a learner can realize any of it. v5 is sparser and longer-horizon than v4, and
v4 is already slow off the floor. That needs a flat-QMIX learnability probe, and per 3.27 the
answer does not follow from the gate.

**Throughput note.** Every run so far has been on CPU: `torch 2.15.0+cpu` on a machine with an
RTX 3070 Ti. VMAS is built for GPU-batched physics and 64 envs on CPU is far below its design
point. `scripts/train.py` already takes `--device` and `get_device("auto")` would select CUDA,
so the only missing piece is the CUDA torch build. Before v5 training, this is worth measuring:
install, then re-run a known v2 config and confirm the curve matches before trusting anything.

### 3.30 The GPU does not help: this workload is kernel-launch-bound, not compute-bound

The README has always said "CUDA on the GPU laptop" and `src/dc/device.py` was written to
select it (`get_device("auto")` -> cuda -> mps -> cpu). Nobody had ever measured it. Every run
in this project to date is CPU, on a machine with an idle RTX 3070 Ti. Measured now, and the
answer is that the GPU is SLOWER. Recording it so the experiment is not repeated.

**Setup.** A separate `.venv-cuda` (the live venv was left alone on purpose: three jobs were in
flight, and swapping torch files under a running process can kill it at the next lazy import).
Version matched exactly to remove the obvious confound -- `torch 2.15.0+cu132` on the GPU
against `2.15.0+cpu` on the CPU, so device is the only variable. Note the README's install line
is STALE: `--index-url .../cu121` tops out at torch 2.5.1, ten minor versions behind what we
run. PyPI's default linux wheel is CUDA-enabled and gives the matching 2.15.0.

**Measured, qmix on v2, identical config:**

| device | num_envs | throughput | GPU util | VRAM |
|---|---|---|---|---|
| CPU (real completed run, probe_v3/qmix) | 64 | **888k steps/hr** | - | - |
| CUDA | 64 | 630k steps/hr | 15% | 1189 MiB |
| CUDA | 256 | 807k steps/hr | 13-17% | 1306 MiB |

The 1024 point was abandoned (see the buffer note below, which makes it useless anyway).

**Diagnosis.** Utilisation is pinned at ~15% and VRAM is flat regardless of batch size, and 4x
the environments bought only 1.28x throughput. That combination means the cost is per-KERNEL-
LAUNCH, not per-FLOP. An episode steps VMAS 400 times sequentially and each step issues a swarm
of tiny kernels; the NUMBER of launches is independent of `num_envs`, so widening the batch does
not touch the thing being paid for. We spend microseconds of launch latency on nanoseconds of
arithmetic, 400 times an episode. The device is idle ~85% of the time waiting for work.

> **Rule.** Do not reach for the GPU on this workload. Making it win is not a config change --
> it needs CUDA graphs, `torch.compile`, or a reduction in VMAS's per-step kernel count. The
> payoff is uncertain and the engineering is real.

**Scaling num_envs is not free anyway, for two reasons found while checking this.**

1. **Gradient steps are SAFE.** `updates_for` (loop.py:286) expresses updates as a rate per 1000
   env steps, not once per round, explicitly "so the update-to-data ratio does not silently
   change with `num_envs`". A 4M-step budget is 16,000 updates at any env count.
2. **The replay buffer is NOT.** `EpisodeReplay` capacity is 1000 EPISODES (base.yaml). At 64
   envs a rollout adds 64 episodes, so the buffer holds ~15 rollouts of history. At 1024 envs a
   single rollout nearly fills it and the second evicts everything prior -- the buffer
   degenerates to "the last rollout" and QMIX goes nearly on-policy. That is an algorithm
   change, not a speedup. Scaling `buffer_episodes` in step (1000 -> 16000) costs multiple GB
   (the code notes ~380 MB per 1000 episodes at N=12) on an 11 GB machine.
3. **Curve resolution collapses.** Eval fires between rounds. At 1024 envs a round is 409,600
   env steps, so a 4M run yields ~10 eval points instead of ~80. Every call made today --
   "v3 took off at 1.5M", "v4 is declining" -- depended on the fine-grained curves.

**Where the throughput actually is.** The machine runs four arms concurrently at 888k steps/hr
each: ~3.5M steps/hr AGGREGATE, higher than any single GPU configuration measured. The
unmeasured lever is the thread split -- all runs use `OMP_NUM_THREADS=4`, and nobody has checked
whether 2 threads x 8 arms beats 4 threads x 4 arms in aggregate. That needs no code change and
no re-baselining (`num_envs` stays 64, so every existing result stays comparable), and it is a
~15 minute test. Do that before any further infrastructure work.

### 3.31 v5 screened on the gate: WORSE than v4, and the episode is far too short

v5 (3.29) was implemented and screened. **The implementation was then lost** -- it lived in the
`/tmp` worktree and the machine rebooted before it was committed. The numbers below are the
surviving record. Re-implementing is ~45 minutes against 3.29 plus the corrections here.

**Controls first, both passed.** The regression row (v4, respawn ON) reproduced 3.27 exactly --
assign 547.6 vs partition 267.0 = **2.05x**, assign/swarm 1.45x -- so the no-respawn changes did
not disturb the existing path. The homogeneous control read `count +0.00  MASS +0.00` exactly,
as 3.24 requires.

**v5 measured.** N=6, M=6, masses `[1.5,1.5,3,3,4.5,4.5]`, crews `[1,1,2,2,3,3]` (demand 12 vs
supply 6, i.e. 2x oversubscribed against v4's 1.5x), 400 steps, 128 episodes, bonus 150, mass
reward, cap 0.06:

| | assign | partition | swarm | dribble | serial |
|---|---|---|---|---|---|
| deliveries | 2.38 | 1.95 | 1.84 | 1.87 | 0.84 |
| return | 542.8 | 396.8 | 393.6 | 395.1 | 281.1 |
| mass deliv | 6.04 | 4.43 | 5.43 | 4.57 | 3.63 |
| completion | 0.40 | 0.33 | 0.31 | 0.31 | 0.14 |
| makespan | 259 | 213 | 258 | 237 | 171 |

**v5 is WORSE than v4 on both numbers that matter:** assign/partition **1.37x** (v4: 2.05x), and
`assign - partition` on MASS **+1.61** (v4: +4.07). assign/swarm 1.38x (v4: 1.45x). Doubling the
oversubscription did not help. `serial` is far behind everything, so at least "splitting beats
not splitting" survives -- that part of the design works.

**Why, almost certainly: the episode is far too short.** Best-case completion is 0.40 -- the
strongest policy delivers 2.4 of 6 packages in 400 steps and the episode ends. The entire
premise of v5 is SEQUENCING (form a crew, finish, dissolve, re-form), and at T=400 with six
packages the run ends while the team is still on its first or second. The finite set never
becomes finite in practice; it just looks like v4 with more packages to choose among, and more
packages gives the BLIND policy more chances to pick a deliverable one by accident -- which is
exactly what the shrinking contrast shows. 3.29 guessed T=600; that was also too low. The next
screen should be T=1200-1600, chosen so `assign` reaches completion ~1.0, and only then is the
assign-vs-partition contrast measuring what v5 was designed to measure.

> **CORRECTION to 3.29, which claimed the gate could settle the decay floor `f`.** It cannot.
> Running v5 with `--decay 0.4` produced *byte-identical* deliveries, completion and makespan;
> only the returns rescaled (542.8 -> 445.7). The gate's policies are fixed heuristics that do
> not read the reward, so ANY reward parameter -- decay, bonus, shaping -- can only re-weight
> behaviour that was already chosen. This is the same blind spot found in the bonus sweep
> (3.27 addendum). **The gate screens TASK STRUCTURE, never REWARD TUNING.** Reward parameters
> can only be screened by training.

**A second 3.29 correction.** It claimed `assign` "picks an affordable subset ONCE" and had to
be rewritten as a scheduler. False: `run()` calls the policy every timestep, so `_targets`
already re-plans continuously from current positions. What no-respawn actually needs is masking
retired packages out of the ordering -- much smaller.

**Three traps found while implementing, all worth keeping for the re-implementation.**
1. The shaping windfall 3.29 predicted is real: parking is a teleport, so both sides of the
   potential must be ZEROED for an inactive package. Freezing is not enough -- with
   `shaping_gamma < 1` a frozen-but-nonzero term drips `(1-g)*shaping_k` every step forever.
2. Stiction drags retired packages back. A package parked on an earlier step has crew 0 < need
   and `just_delivered` False, so without an `active` guard it takes the revert path every step
   for the rest of the episode. Same family as the 365-deliveries bug.
3. Park at ~3 semidims, not 10. Parked coordinates enter the state vector raw, and feeding a
   network values an order of magnitude outside its training range invites trouble. 3x is
   already unreachable since agents are clamped to +/-1 semidim.

### 3.32 OPERATIONAL: run outputs must not live in /tmp

The machine rebooted on 2026-12-06 at ~18:07 and took everything in `/tmp` with it. Lost:

* every training run in flight -- v4 qmix seed 0 (3.17M/4M), v4 qmix seed 1 (0.41M/4M), and the
  v2 ladder resumes `oracle` (3.48M/4M) and `uniform_s` (3.53M/4M), **including their
  checkpoints**, so none of them can be resumed; they restart from zero;
* the completed-run artefacts for probe_v2, probe_v3 and the finished `full`/`detached` v2 arms
  -- the metrics.csv and checkpoints, though every NUMBER is preserved in 3.26-3.27 and the
  corrected GIFs live in `figures/replay_probe/` on /home;
* the `env-coalition` worktree, and with it the uncommitted v5 implementation (3.31).

Commits survived: a git worktree stores objects in the MAIN repo's `.git`, so every commit made
inside the worktree is safe. Only uncommitted work and run outputs were lost.

> **Rule.** `--run-root` must point somewhere durable (`experiments/` or `~/dc-runs/`), never at
> the scratchpad. The scratchpad is correct for scripts and intermediates and is documented as
> clearable at any time; it was the wrong home for 10-hour runs and for a worktree holding
> uncommitted source. Commit branch work as soon as its tests pass, rather than at the end of a
> session.

### 3.33 v5 FAILS the gate at every (M,T): longer episodes make the SWARM optimal

3.31 found v5 worse than v4 and blamed the episode length -- at T=400 the best policy completed
only 0.40 of the set, so sequencing never happened. That diagnosis was tested by sweeping
M in {4,6} x T in {400,800,1200,1600}, no respawn, bonus 150, mass reward, 128 episodes.
The rebuilt gate first reproduced v4 exactly (547.6/267.0 = 2.05x), so these are comparable.

| M | T | assign/partition | **assign/swarm** | completion (assign) |
|---|---|---|---|---|
| 4 | 400 | 2.25x | **1.29x** | 0.47 |
| 4 | 800 | 2.52x | **1.07x** | 0.68 |
| 4 | 1200 | 2.53x | **0.90x** | 0.72 |
| 4 | 1600 | **2.62x** | **0.86x** | 0.75 |
| 6 | 400 | 1.37x | 1.38x | 0.40 |
| 6 | 800 | 1.40x | 1.07x | 0.54 |
| 6 | 1200 | 1.50x | 0.92x | 0.63 |
| 6 | 1600 | 1.54x | 0.82x | 0.66 |
| **v4 (respawn, reference)** | 400 | 2.05x | **1.45x** | n/a |

**The episode-length diagnosis was half right and the conclusion is still no.** Raising T does
exactly what 3.31 predicted to the membership contrast: `assign/partition` climbs from 2.25x to
2.62x at M=4, beating v4. But it simultaneously destroys the other column. **`assign/swarm`
falls below 1.0 -- a completely group-blind swarm BEATS the mass-aware assignment** at every
T >= 1200, reaching 0.82x at M=6/T=1600. `serial` overtakes `assign` too (867 vs 762 at
M=4/T=1600).

**Why, and it generalises 3.27's trade-off into a wall.** Six agents always clear any single
breakaway threshold, so moving the whole fleet through packages one at a time always works;
splitting only risks stranding a crew. Time is what makes that strategy affordable. A long
episode with a finite set is precisely the regime where "do everything serially with everyone"
is near-optimal -- and it requires no coalition structure whatsoever. Every increment of T buys
membership contrast at the cost of the thing that makes coordination necessary at all.

> **Rule, stronger than 3.28's.** Making the task "harder" by adding time or packages is
> self-defeating. Scarcity of TIME is what forces concurrency; scarcity of AGENTS is what forces
> correct assignment. v5 relaxed the first to sharpen the second, and the first turns out to
> dominate. A useful task needs the episode SHORT enough that serial execution cannot finish.

**Verdict: do not train v5.** It fails the go/no-go -- the requirement was beating v4 on
`assign/partition` *while* keeping a healthy swarm margin, and no (M,T) does both. **v4 remains
the best task we have**, and has the best swarm margin of anything measured (1.45x). The
closest v5 contender, M=4/T=400, is v4-without-respawn: better membership contrast (2.25x vs
2.05x) but a worse swarm margin (1.29x vs 1.45x), which is not a trade worth days of compute.

**Cost of this finding: about two hours**, against the several days a v5 ladder would have cost
(T=1600 quarters the episodes per env-step budget, so arms would need 8-16M steps). This is the
gate working exactly as intended, for the third time (3.28, 3.31, 3.33).

### 3.34 The decay reward does not rescue v5 -- and the gate was silently unconfigured

Two findings from 2026-12-07, one methodological and one that closes v5.

**(a) coalition_gate.py accepted `--env` and ignored most of it.** Four physics settings came
from gate defaults, not the yaml: `package_mass`, `package_max_speed`,
`delivery_bonus_mass_scaled` (FORCED to `args.mass_reward`, i.e. False) and
`package_stiction_crew` (`None` -- *no hard crew threshold at all*). The header printed `needs`,
derived from mass alone and display-only, so a flagless run announced

    masses [1.5, 3.0, 4.5, 4.5]  ->  crews needed [1, 2, 3, 3]

while `STIC` was `None` and no crew was ever required. Four wrong-but-plausible screens resulted
before the cause was found. Fixed in `977570f`: each falls back to the yaml, flags still
override, and a new `ENFORCED:` line prints the RESOLVED physics. Acceptance: `--env v4.yaml`
with no flags now gives 2.05x/1.45x (was 0.88x/1.66x).

**No recorded result changes.** 3.27 and 3.33 passed the flags explicitly, which is why 3.33
replicated *exactly* once they were restored: 547.6/267.0 = 2.05x, and the v5 T=400 row came
back byte-identical to the surviving `sweep_M4_T400.txt` (474.3/210.4/366.5/354.2/297.7).

**(b) The decay reward, screened at last.** The time-decaying delivery bonus was Abhishek's
proposal; the env code and 14 tests existed since `67fe390` but 3.33's sweep never used it.
A delivery pays `f + (1-f)*(1 - t/T)`; f=1.0 is no decay. No respawn, bonus 150, mass, 128 eps.

| T | floor | assign/partition | assign/swarm | makespan (assign) |
|---|---|---|---|---|
| 400 | 1.0 | 2.25x | 1.29x | 242 |
| 400 | 0.5 | 2.16x | 1.32x | 242 |
| 400 | 0.25 | 2.10x | 1.33x | 242 |
| 400 | 0.0 | 2.04x | **1.35x** | 242 |
| 600 | 1.0 | 2.38x | 1.17x | 354 |
| 600 | 0.5 | 2.28x | 1.18x | 354 |
| 600 | 0.25 | 2.23x | 1.18x | 354 |
| 600 | 0.0 | 2.16x | 1.18x | 354 |
| **v4 (respawn, T=400)** | — | **2.05x** | **1.45x** | n/a |

**NO CELL BEATS v4 ON BOTH AXES.** Decay slides along the same trade-off rather than lifting it:
every step of decay buys swarm margin by spending membership contrast. The best margin it can
reach, 1.35x at T=400/f=0.0, has simultaneously surrendered the contrast advantage that was v5's
entire reason to exist (2.04x vs v4's 2.05x). At T=600 it does not even do that -- the margin is
pinned at 1.17-1.18x across the whole range.

**Why, and it is visible in one column: makespan does not move.** 242 at T=400 and 354 at T=600
for *every* floor. Decay re-prices trajectories it cannot change. It punishes LATENESS, but the
swarm is not late -- at T=600 `swarm`'s makespan is 405 against `assign`'s 354, a margin far too
small for a multiplier applied to both to flip the ordering. To beat a group-blind blob you need
a task where the blob *cannot finish*, not one where it finishes slightly later and is fined.

> **Corollary to 3.33's rule.** Reward shaping cannot manufacture coalition structure that the
> TASK does not contain. 3.27 established the gate cannot screen reward parameters; this is the
> converse and the sharper statement -- a reward parameter cannot rescue a task the gate rejects.
> Both of v5's levers (episode length, 3.33; delivery decay, here) move along the contrast/margin
> frontier. Moving the frontier needs a change to the physics or the geometry.

**v5 is closed.** Every element of the design has now been screened: no respawn (3.33), finite
set with M and T swept (3.33), short episodes T=400/600 (3.33 + here), and time decay (here).
v4 remains the best task measured, and has the best swarm margin of anything: 1.45x.

### 3.35 The v4 ladder COMPLETES: five arms land within 0.22 deliveries, and the learned grouping collapses to one team

All five arms on v4 @ `delivery_bonus: 25` + `delivery_bonus_mass_scaled`, seed 0, run to the
same 4,019,200 steps. Mean of the last 8 evals:

| arm | grouping information it is given | deliveries | return | ARI (late) |
|---|---|---|---|---|
| `uniform_s` | **none** -- constant 1/6 matrix | **2.34** | +264 | 0.135 |
| `qmix` (flat) | no coalitions at all | 2.33 | +246 | -- |
| `full` | learned, trained by the TD gradient | 2.20 | +253 | 0.180 |
| `oracle` | **perfect** -- ground-truth contact labels | 2.16 | +245 | 1.000 |
| `detached` | learned, structure losses only | 2.12 | +260 | 0.160 |

**The registered question resolves as a wash.** `full` 2.20 vs `detached` 2.12 is inside eval
noise -- `detached` read 2.62 an hour before the end and fell back to 2.12. This replicates 3.26
on v2 (3.58 vs 4.08). EXPERIMENT_PLAN section 7's primary success criterion is not met on v4
either.

**The controls say something larger.** The total spread across arms ranging from zero
information to ground truth to no coalitions at all is **0.22 deliveries**. `oracle` is an upper
bound on what any contact-based membership provider can extract, and it finishes *below* a
matrix containing no information. 3.17 and 3.26 now replicate on the hardest task we have.

**ARI recovered post-hoc.** The v4 runs logged empty ARI columns, but `dump_records: true` saved
`assignments`, `gt_coalitions` and `in_contact` for all 81 evals x 16 episodes
(`scripts/v4_ari_posthoc.py`). Grouping quality **declines** over training in both learned arms:
`full` 0.385 -> 0.180, `detached` 0.442 -> 0.160, against a no-information floor of 0.135 set by
`uniform_s` (whose ARI is pure argmax tie-break noise). Training moves the memberships AWAY from
the contact structure, not toward it. More budget does not fix this, and 3.26's logic applies:
even if it did, `oracle` bounds what the fix would be worth.

**The mechanism, finally visible.** `scripts/dump_S.py` pulls the real soft `S` out of each
checkpoint. At 4M, one timestep:

```
oracle              full                      detached             uniform_s
0 0 1 0 0 0        .12 .16 .09 .15 .25 .23   0 .33 .67 0 0 0      .17 x 6
0 0 0 0 1 0        .17 .17 .11 .15 .21 .19   0 .33 .67 0 0 0      .17 x 6
0 0 1 0 0 0        .50 .13 .06 .11 .11 .10   0 .33 .67 0 0 0      .17 x 6
0 0 1 0 0 0        .06 .17 .09 .16 .27 .25   0 .33 .67 0 0 0      .17 x 6
0 0 1 0 0 0        .04 .15 .09 .15 .31 .26   0 .33 .67 0 0 0      .17 x 6
0 0 0 0 1 0        .05 .17 .10 .16 .27 .24   0 .33 .67 0 0 0      .17 x 6
```

`detached` has **six identical rows**. Note this corrects a reading taken from the logged
`mean_max_membership` (~0.20): `detached` is not near-uniform, it is SHARP (max 0.67) and
completely undifferentiated across robots. Sharpness without information. Counting distinct
slots in use per timestep, excluding the background slot: `oracle` 2.40, `full` 1.35,
`detached` 1.00. **Both learned arms collapse to a single grand coalition** -- which is exactly
the swarm that 3.15 showed the physics rewards.

**The parameter confound, measured.** Built both mixers against the real v4 spec (N=6, M=4, K=5,
state 42, obs 28) and counted trainable parameters:

| arm | agent | mixer | total | vs QMIX |
|---|---|---|---|---|
| `vdn` | 27,525 | 0 | 27,525 | 0.55x |
| `qmix` | 27,525 | 22,849 | 50,374 | 1.00x |
| `oracle` / `uniform_s` | 27,525 | 36,450 | 63,975 | **1.27x** |
| `full` / `detached` | 27,525 | 67,624 | 95,149 | **1.89x** |

CoalitionMix mixer: membership GNN 31,174 + `g` 15,680 + `g_bg` 11,040 + `w_head` 6,913 +
`b` 2,817. **No width-matched QMIX has been run**, so 3.26's "~2x architectural win" on v2 stays
confounded. The cleanest unconfounded statement is internal: `uniform_s` carries 1.27x and drops
the entire 31K-parameter GNN, and matches or beats `full` on both task versions -- the membership
network is paid for and returns nothing.

**Were the curves converged?** No, and this is the honest caveat. OLS slope over the last 25% of
each run, deliveries per 1M steps: `full` +0.71, `qmix` +0.65, `uniform_s` +0.46, `detached`
+0.29, `oracle` -0.08. Several arms were still climbing at 4M, so the LEVELS are a 4M snapshot,
not an asymptote. The ORDERING is what the oracle control settles.

### 3.36 VMAS `discovery` is the first task to beat v4 on BOTH gate axes

The diagnosis from 3.28 and 3.33 is that our transport family makes extra robots FREE: once a
crew clears the stiction threshold, over-committing costs nothing, so only group SIZE matters
and a constant matrix gets size for free. What is missing is scarcity of ATTENTION -- a robot
committed to package A must be permanently lost to package B.

VMAS ships a scenario with exactly that property and we had not noticed: **`discovery`**
(`vmas/scenarios/discovery.py`, 1.5.2). A target is collected only when `>= agents_per_target`
robots are inside `covering_range` AT ONCE. The VMAS paper describes it as an adaptation of the
Stick Pulling Experiment, which is a coalition-threshold task by construction.

`scripts/discovery_gate.py` ports the three scripted policies to it. `assign` = fixed crews of
exactly k, each to its own target; `partition` = one robot per target, crews never form;
`swarm` = all N to the nearest target as one blob. `targets_respawn` forced False, so a collected
target is gone and an ignored one is forfeited.

| N | M | k | T | assign | partition | swarm | **a/p** | **a/s** |
|---|---|---|---|---|---|---|---|---|
| 6 | 12 | 2 | 60 | 10.09 | 2.38 | 6.12 | **4.25x** | **1.65x** |
| 6 | 12 | 2 | 40 | 7.16 | 1.81 | 4.41 | 3.95x | 1.62x |
| 6 | 8 | 2 | 60 | 7.28 | 1.91 | 5.00 | 3.82x | 1.46x |

v4 -- the best task we have ever measured -- scores **2.05x / 1.45x**. `discovery` at
N=6/M=12/k=2/T=60 doubles the membership contrast AND improves the swarm margin. It is the first
candidate to improve on both axes at once, which 3.34 established no v5 variant could do.

Ignore the k=3 rows in `results/discovery_gate_sweep.txt`: `partition` sends one robot per target
and can never reach a 3-crew threshold, so it scores ~0.03 and `a/p` explodes meaninglessly. The
honest k=3 reading is the swarm margin, 1.03-1.27, which is WORSE than k=2.

**Two patches `discovery` needs before it is usable.** (1) The stock reward credits every robot
inside the radius and then divides by a hardcoded 2, so 3 robots on a 2-crew target pay 1.5
instead of 1.0 -- a residual swarm incentive. Make it a flat constant per covered target.
(2) `targets_respawn=False`. A per-target `agents_per_target` list (1/2/3) would be the next
step, and is where group IDENTITY starts to matter rather than group size.

**Not started, and deliberately.** This is a gate result from scripted policies. 3.27 is the
record of a task that passed the gate and was still unlearnable, so `discovery` needs a flat-QMIX
learnability probe before it means anything. It also needs a `DiscoveryEnv` wrapper satisfying
our `EnvSpec` and batch contracts -- the observations are 19-dim lidar, there is no goal zone,
and the info keys differ. That is hours of work, not a config change.

### 3.37 OPERATIONAL: the lightning-talk deck, and what Akhil needs to reproduce it

`DynaCoalition Lightning Talk.pptx` is Akhil's deck edited in place (same theme, master and
accent shapes), cut from 14 slides to 10, with every figure regenerated from the completed v4
ladder. Speaker notes on all ten; spoken content is ~320s against a 300s limit.

Build chain, all on `main`:

| script | what it makes |
|---|---|
| `scripts/talk_figures.py` | the learning-curve and ARI figures |
| `scripts/fig_S.py` | the real S matrices (needs `dump_S.py` output) |
| `scripts/dump_S.py` | pulls soft `S` out of a checkpoint |
| `scripts/v4_ari_posthoc.py` | ARI from the saved eval records |
| `scripts/discovery_gate.py` | the `discovery` gate |
| `scripts/build_talk_deck.py` | rewrites the pptx |
| `scripts/add_speaker_notes.py` | speaker notes |
| `scripts/preview_deck.py` | renders the pptx to PNGs (no LibreOffice on this box) |

**The one thing that will trip Akhil up:** `scripts/dump_S.py`, `scripts/replay.py` and anything
else that STEPS the v4 environment must run from the `env-coalition` worktree, because
`package_stiction_crew`, per-package `package_mass` and `delivery_bonus_mass_scaled` are
implemented there and not on `main`:

```
cd /home/abhis/dc-env && export PYTHONPATH=/home/abhis/dc-env/src
/home/abhis/DynaCoalition/.venv/bin/python /home/abhis/DynaCoalition/scripts/replay.py ...
```

**Never `python -I`** -- it implies `-E`, drops `PYTHONPATH`, and silently loads `main`'s stock
scenario. VMAS then warns `kwargs passed but not used` and crashes on the mass list. This cost
two rounds of GIF rendering. Scripts that only READ artefacts (`v4_ari_posthoc.py`,
`talk_figures.py`, `fig_S.py`, `discovery_gate.py`) run fine from `main`.

`env-coalition` remains **unmerged** pending a decision together, which is why this hazard
exists at all.

**Renderer changes (`scripts/replay.py`).** Packages are physically identical in VMAS but differ
in mass, so weight is shown by shade (darker = heavier) and by printing the minimum crew on each
box -- never by drawing them bigger, which would misstate the collision geometry. Added a running
delivery counter; the old caption printed the episode's FINAL total at every frame including
frame 0.

### 3.38 The learner could never see the quantity the task is built around

3.35 closed the v4 ladder with all five arms inside 0.22 deliveries, `oracle`
included. Reading the observation explains it without appealing to task design
at all.

**What an agent saw, before this section.** `_refresh_obs` emitted
`[own pos(2), own vel(2)]` plus, for each of `obs_k_packages = 2` packages,
`[vector to it(2), vector it->goal(2), its velocity(2)]` -- 16 dims, plus a
6-dim agent-id one-hot, so `fc1` takes 22. Confirmed against the trained
checkpoints, not the config.

Four things are absent:

1. **Crew requirement.** v4's premise is `package_stiction_crew: [1, 2, 3, 3]`
   and no agent can tell a 1-crew package from a 3-crew one.
2. **Mass.** Also absent, so the requirement cannot even be inferred. Velocity
   is no help: stiction freezes a below-crew package completely, so "too heavy
   for us" and "nobody is pushing it" look identical.
3. **Package identity.** `_nearest_k` sorts by DISTANCE, so observation slot 0
   means "whatever is closest right now" and changes as the agent moves. Nothing
   package-specific is learnable.
4. **Other agents.** Not position, not velocity, nothing. SMAC gives allies'
   distance, relative x/y, health, unit type and optionally last action; MPE
   gives all other agents' relative positions. Transport gave none.

**And the graph net has the same blind spot, which is the part that matters.**
`S = softmax(GNN(W, sg(h), x)/T)` where `W` is a distance affinity, `h` comes
from the agent GRU reading the observation above, and `x = agent_features` is
`[pos, vel, offset to nearest package, distance]`. No mass, no crew. **The
membership network was asked to group agents by crew requirement without ever
being shown a crew requirement.** `global_state`, which conditions the mixer,
omits mass as well.

This bounds the whole hypothesis mechanically. `oracle` hands the MIXER the true
grouping, but the policy still cannot see which package needs what, so the
information has nowhere to go. It also meets 3.28 from the other side: if
reactive assignment is not representable, the best available strategy is a
convention fixed at reset, and a constant `S` is sufficient **by construction**.

**Why this axis is safe, unlike 3.28's heterogeneity.** The gate's `assign`
policy already runs with full information -- all positions, all masses, all
crews -- so the gate ratios are a ceiling computed under perfect observability.
Enriching the observation moves the learner toward that ceiling and cannot
overshoot it. No re-gating is required and the task is untouched.

**What was added** (`configs/env/transport_coalition_v4_obs.yaml`), all four
channels at once, every flag defaulting to False so every pre-3.38 config is
byte-identical:

| flag | effect |
|---|---|
| `obs_all_packages` | all M packages in FIXED index order -- stable identity |
| `obs_package_attrs` | per package: required crew and mass, normalised |
| `obs_crew_count` | per package: agents touching it now ("we are one short") |
| `obs_other_agents` | every other agent's relative position and velocity |

`obs_dim` 16 -> 60, `x_dim` 7 -> 10. The agent net grows ~26.8K -> ~30K against
a 62.9K mixer. Nothing else changed: the graph net, the mixer and the replay
buffer all size from `spec`, so the only hard-coded constant in the path was
`if spec.x_dim != 7`. Sight radius is effectively infinite (MPE convention); a
real limit is the obvious next knob and was left out to avoid a confound in the
first measurement. 353 tests pass, 20 of them new in `tests/test_observability.py`,
including one that perturbs only the crew channel of `x` and asserts `S` moves.

**A reference number that was wrong.** The gate reads 2.05x / 1.45x on
`transport_coalition_v4.yaml`, which sets `delivery_bonus: 150`. Every arm in
3.35 actually trained at **bonus 25**, because 150 does not learn. Gating the
same physics at 25 gives **1.83x contrast / 1.79x swarm margin**. So the task we
trained is not the task "2.05x / 1.45x" describes -- it has somewhat less
membership contrast and the **best swarm margin we have ever measured**, ahead
of `discovery`'s 1.65x (3.36). Quote 1.83x / 1.79x for anything concerning the
b25 runs.

**Not yet run.** Nothing has been launched. The plan is `qmix`, `oracle` and
`uniform_s` on the enriched config: `qmix` against the finished 2.33 baseline
says whether observability helps at all, and `oracle` vs `uniform_s` is the
question that has failed twice. `full`/`detached` earn compute only if `oracle`
beats `uniform_s`.

## 3.39 Observability has a cost, and `obs_all_packages` is where it lives

The enriched config from 3.38 was run as a `qmix` arm to 4M and **lost badly**:
**0.69 deliveries / +111 return**, against the b25 baseline's **2.38 / +260**.
Turning the learner's lights on made it worse. Two probes isolated which of the
four channels did the damage, both `qmix`, seed 0, to 2.02M:

| config | `obs_dim` | channels | @1.9M |
|---|---|---|---|
| baseline | 16 | none | **+170.1 / 1.08** |
| probe A | 22 | attrs + crew count | +74.3 / 0.31 |
| probe B | 42 | attrs + crew count + other agents | +108.2 / 0.45 |
| 3.38 full | 60 | all four, incl. `obs_all_packages` | +10.3 / 0.03 |

**`obs_all_packages` is the culprit.** Dropping it recovers the task; keeping it
kills it. It replaces the distance-sorted "2 nearest packages" block with a
fixed-identity block over all 4, and that sorted block turns out to be a
load-bearing inductive bias -- "the thing near me" is how the policy navigates.
The lesson is that **attributes do not need stable identity**: "the package
nearest me needs 3 robots" rides perfectly well on a distance-sorted slot. We
added identity to carry the attributes and paid for identity we did not need.

**Read the remaining gap as step-lag, not as a ratio.** At a fixed step probe B
looks like 64% of baseline return and 42% of its deliveries, and the delivery
ratio *widens* with training -- which looks like divergence. It is not. The
curve is steep, so a fixed-step ratio is the wrong statistic. Probe B reaches
+108 return at 1.9M where baseline reached it at ~1.65M, and 0.45 deliveries at
1.9M where baseline reached it at 1.6M: the **same curve shifted right by ~275k
steps, ~15%**. That is the capacity tax for widening `fc1`'s input 16 -> 42
without widening `fc1`. Probe A lagged ~500k for *less* information, so the
other-agent channel appears to pay for itself -- though A and B are within noise
of each other on last-8 evals and this is one seed.

`ari_contact` is 0.000 across all four. Expected and uninformative: these are
all flat `qmix` arms with no membership network.

**What this does and does not establish.** It establishes only that the enriched
observation does not break the task. Whether it lets `full`/`oracle` beat `qmix`
is untested -- and that is the question 3.38 existed to answer. The reason to
expect a different answer than 3.35 is specific: in 3.35 `oracle` had a *perfect*
S matrix and still did not win, but the agents could not see crew requirements,
so a correct grouping could not be **executed**. `transport_coalition_v4_obsB.yaml`
is the first config where both halves are present -- the mixer can be told who
should team up, and the policy can see which package needs three robots.

The ~15% tax does not contaminate that comparison: `qmix` runs inside the same
ladder on the same observation and absorbs the same tax.

**If the obsB ladder is null too, that is the result and we stop.** A second
null on a config where the learner can finally see what it is graded on closes
the observability explanation rather than leaving it open, which is a stronger
negative than 3.35 on its own.

## 3.40 Forcing superadditivity, and fixing the collapse, changed the structure but not the score

3.39 ended with `oracle` ~= `uniform_s`: a *perfect* partition scored the same
as a constant one. Before changing anything we audited the whole stack. **Six
of eight hypotheses died under test**, and recording that matters more than the
two that lived, because each had looked obviously right:

| hypothesis | verdict | evidence |
|---|---|---|
| `g`'s elu nonlinearity is unreachable | **refuted** | 25% of units sit on the bent branch, min pre-activation -1.67 |
| the GNN over-smooths | **refuted** | trained net keeps MORE agent spread than random init (0.355 vs 0.173) |
| `b(s)` makes S redundant | **refuted** | `b(s)` std 0.21 against the coalition terms' 28.6 |
| the TD gradient into S is misdirected | **refuted** | dQ_tot/dS: who-with-whom 18.6 > background 11.8 |
| the curriculum suppresses S early | **refuted** | `mean_max_membership` rises monotonically through the anneal point |
| sigma=0.5 disconnects the affinity graph | **refuted** | median W = 0.35, only 12% of pairs below 1e-4 |
| `g` is near-linear over its operating range | **confirmed** | 0.19-0.52% deviation from a straight line |
| `cap: 4.0` fails to oppose collapse | **confirmed** | binds on 45.4% of steps, collapse happens anyway |

A probe that claimed `phi_k` had NO effect on the slot head was **wrong**: it
sampled a single timestep where every slot was empty, so all `phi_k` were
identical by construction. Measured across 5,521 timesteps with >=2 occupied
slots, slopes vary ~31%. Lesson: probe where the thing you are measuring exists.

**The two interventions.** `quadratic`: an explicit `relu(Q_k)^2` term with a
softplus coefficient, forcing the curvature a threshold task needs (a package
needs 3 agents or does not move AT ALL) while keeping dg/dq >= 0 so IGM holds.
A test asserts the curved mixer is *more* partition-sensitive than the linear
one. And `cap: 3.0` for the learned arm.

**The structure moved a long way.**

| | 3.39 `full` | 3.40 `full_sa` |
|---|---|---|
| ARI (contact) | +0.1486 | **+0.2424** |
| shuffled floor | +0.0636 | +0.0717 |
| timesteps all-in-one-slot | 64.0% | **15.9%** |
| deliveries at 3.8M | 2.08 | 2.05 |

The collapse broke. Performance did not move.

**That is now TWO independent manipulations of partition quality with no
performance response**: perfect-vs-constant (`oracle` vs `uniform_s`), and
ARI 0.24-vs-0.15 (`full_sa` vs `full`). Partition quality varied across
essentially its whole range, by two different mechanisms, and the task score
never answered.

**The one unresolved signal.** With the superadditive term, `oracle_sa` leads
`uniform_s_sa` by +0.10 to +0.21 on wide end-of-training windows, where with
linear `g` the gap is exactly 0.00. Correct sign, right magnitude. But a
32-episode greedy eval puts the same gap at only **+0.09** (2.25 vs 2.16), well
under half a standard error. **One seed per arm; there is no valid error bar.**
Do not report the per-window sigmas: consecutive evals within a run are
autocorrelated, so n=40 evals is not n=40 samples.

**A confound to state, not bury.** `cap = N/2 = 3` coincides with this task's
largest crew requirement. `cap_loss`'s own docstring forbids setting the cap
from task knowledge. Some of the ARI gain may be the cap mechanically making
groups of about the right size. A reader is entitled to ask.

**A threat to our one positive claim.** At 4M every coalition arm has plateaued
(slopes -0.29 to +0.09 deliveries/1M) but flat `qmix` is still climbing at
**+0.84 del and +72 return per 1M**, sitting at 2.07 -- exactly where the
coalition arms stopped. "CoalitionMix beats flat QMIX" was measured where one
side had converged and the other had not. Extrapolating, qmix passes 3.0 by 6M.
Until qmix is run to convergence the honest claim is **"converges faster,"
not "performs better"** -- and it may yet be "to a lower ceiling."

## 3.41 Seeds, a matched horizon, and the number that explains the whole week

Three results closed on 11 Dec. **Quote these, not the single-seed numbers in
3.39 and 3.40.**

**1. The headline negative, now with an error bar.** `oracle` and `uniform_s`
at three seeds, measured over the last 600k before 3M:

| | seed 0 | seed 1 | seed 2 | across seeds |
|---|---|---|---|---|
| `oracle` (perfect partition) | 2.51 | 1.21 | 1.46 | **1.73 +- 0.69** |
| `uniform_s` (constant 1/6) | 2.34 | 1.65 | 1.82 | **1.94 +- 0.36** |
| gap | +0.17 | -0.44 | -0.35 | **-0.21 +- 0.33** |

t = -1.11 on 2 df; |t| must exceed 4.30 for p<0.05. A **perfect** partition is
not better than **no** partition, and in 2 of 3 seeds it is slightly worse.

**2. The number that explains everything we got wrong this week.** `oracle`
ranges 1.21 to 2.51 across seeds -- a factor of two -- while the between-arm
effect is 0.21. **The seed noise is three times the effect size.** Every
single-seed comparison we made, and every mid-training reversal we chased, sits
inside that noise. Concretely: at 2.4M, seed 2 showed `oracle` 0.91 against
`uniform_s` 1.80, a -0.89 gap that closed to -0.06 by 3M. Four separate times
a mid-curve gap evaporated by plateau.

**Methodological rule for the writeup: compare only at plateau, never
mid-curve, and never on one seed.** On this task the honest statement is that
any coalition-structure effect is smaller than the seed-to-seed noise floor.

**3. Flat QMIX wins at a matched horizon.** 3.40 flagged that qmix had not
converged at 4M. Run out to 6M it reaches **2.60 +- 0.26** against `full`'s
**2.24 +- 0.23** at the same 6M. Every coalition arm is flat from 4M onward
(`oracle` 2.41 -> 2.42 -> 2.42 through 4.9M; `uniform_s` 2.41 -> 2.41 -> 2.30);
only qmix climbs (1.92 -> 2.16 -> 2.44 -> 2.48 over the same span).

**DO NOT claim CoalitionMix beats flat QMIX.** The defensible claim is
**"converges faster, plateaus lower."**

**A prediction I got wrong.** I argued `full` would not improve with more steps,
from its 0.00 del/1M slope. It went **2.08 -> 2.24** over 4M -> 6M. The
more-parameters-need-more-steps argument has some support. But qmix gained
**+0.53** over the same window against full's +0.16, so the extra 30k GNN
parameters are not starved of training -- they are simply not buying anything.

**Runs cancelled on evidence.** Five seed-0 extensions to 6M were abandoned
after a reboot: their partial data (0.5-1.4M of extension each) already showed
every coalition arm flat, so finishing them could not change the ordering.
Checkpoints remain on disk.

**Still n=1: the only positive.** The 3.40 collapse fix (ARI 0.149 -> 0.242,
all-in-one-slot 64% -> 16%) has no replication. `full` and `full_sa` are running
at **seed 2** -- deliberately not seed 1, which Akhil's 16-core instructions
assign -- so the seeds compose rather than collide.
