# Akhil's side: design decisions, assumptions, and open questions

For Abhishek. This explains what I built, why I made each choice, and which parts need
your input. Everything here is about the files I own (environment, physics, evaluator, controls, VAST).
I have **not** edited any shared file (`contracts.py`, `fake.py`, `base.yaml`,
`pyproject.toml`, `device.py`, `seeding.py`). Abhishek made five small edits in *my* files and a few in shared ones
in response to my earlier questions; section 1 lists them so nothing is a surprise.

**Status:** Sets 1 to 5 are done, including VAST-spatial (unblocked by `abhishek.md`). All 14 original questions are
answered. What I changed in response (RNG isolation, `delivered_mask`, a flaky-test fix, a VAST smoke test) is in
section 1.2 and has been **run and passes** on my M1 and on his machine. Nothing of mine has been trained yet; Sync A (does
anything learn?) has not passed, for the reason given below.

**Since Sync A:** Abhishek's training loop runs on the real env and QMIX learns to stand still. His
`scripts/heuristic_ceiling.py` shows the env is fine and the reward is deceptive (section 3.4). I added opt-in
reward options and a curriculum, fixed the code defaults, and dropped the scripted baseline I had started in favour
of his. All of that has now been run on my M1: `tests/test_reward.py` plus `tests/test_env_contract.py` give 32 passed, and the full
suite gives 264 passed, 1 skipped (the `rliable` import on pandas 3, expected).

**Since the grid:** Abhishek ran the full ladder (QMIX, VDN, Full, Detached, oracle, position clustering, random and uniform S) at
N=6 to 3M steps, 5 seeds, found no Full-vs-Detached effect, and changed `analysis/aggregate.py` to stop it printing false
conclusions. I adopted his change, fixed a third false conclusion in the same function, switched the paired interval to the t
interval his `ladder_report.py` uses, and added a power and multiplicity analysis for the report (sections 1.5 and 7.5).

*This file is updated after every set. See the update log at the end.*

---

## 1. Where we stand with Abhishek

### 1.1 The 14 questions: all answered

| # | Topic | Resolution |
|---|---|---|
| 1 | Env step API | Accepted as written. Synchronous full-length episodes also simplify his replay buffer (no ragged padding outside the fake env). |
| 2 | Physics kwargs | `TransportEnv(spec, num_envs, device, seed, **cfg.env.physics)`. |
| 3 | Time limit | **Bootstrap through the 200-step limit**: no `(1 - done)` factor. `dones` stays as a truncation marker; `Architecture.md` §7 and §11 updated. I agree (section 1.3). |
| 4 | Dumping records | `write_record(record, run_dir)` stays the only thing the trainer imports from my side. |
| 5 | `-1` assignments | Accepted. His flat baselines report `S = None`, which tells the loop to write `-1`. |
| 6 | `metrics.csv` ownership | Accepted. His `logging.py` writes trainer columns via `blank_metrics_row`; my tool fills ARI and switch rate. |
| 7 | Delivery events | He will emit `meta["deliveries"]`. `delivered_now` is only a count, so I added `delivered_mask` (section 1.2). |
| 8 | `gt_coalitions` T+1 | **Done.** `contracts.py`, `fake.py`, `test_contracts.py` and `Architecture.md` §8 changed; callers align `gt[:, :-1]` online and `gt[:, 1:]` on the target side. |
| 9 | `qmix.py` interface | **Closed.** `QMixer(n_agents, state_dim, *, mixing_embed_dim=32, hypernet_embed=64, hypernet_layers=2)`; `build_vast_spatial` works unchanged. His tests build VAST with the real mixer. |
| 10 | Loader convention | Confirmed: `membership.target(**args)`, `mixer.target(spec, **args)`. `CoalitionMix.forward` also passes `gt` and `mask`, so `VASTSpatial.forward` now accepts and ignores them. |
| 11 | Offset sign | Fixed at the source: `fake.py` now stores `package - agent`, like `transport.py`. `offset_sign=+1` (default) is right everywhere; the flag stays as an escape hatch. |
| 12 | `metrics.csv` assumptions | Confirmed. Refinements: `run_id = {algo}_n{N}_s{seed}`, and `wall_clock_s` is cumulative **training** seconds, excluding evaluation and record dumping. My synthetic data deliberately uses a `synth_` prefix; the analysis never parses `run_id`. |
| 13 | `rliable` | Removed from the `analysis` extra (pandas 3.1.2 breaks `rliable.library`). To cross-check, install it with `pandas<3`. |
| 14 | `metrics.csv` roots | `experiments/gpu/<run_id>/` for his runs, `experiments/mac/<run_id>/` for mine. Overhead ratios never mix machines. |

Abhishek's five edits in my files: `transport.py` (`torch.stack(gt[:-1])` became `torch.stack(gt)`), `vast.py`
(`forward` accepts `gt` and `mask`), and `tests/test_providers.py` (`gt` sliced `[:, :-1]`; two `offset_sign=-1`
calls back to the default). His note on my `test_analysis.py` flakiness was correct and is fixed below.

### 1.2 What I did in response (this round)

| Item | What changed | Status |
|---|---|---|
| **Env RNG stream** (his §5.1) | The env owns a `torch.Generator` seeded from `seed`. Respawns draw from it directly. Reset layouts, which VMAS draws from torch's *global* RNG, run inside a forked global-RNG block seeded from that generator, then the global state is restored. | Done; tests pass |
| **A hidden side effect, removed** | `make_env(seed=...)` made VMAS call `torch.manual_seed(seed)` on the **global** RNG when the env was built. The env no longer passes `seed` to VMAS. **If any code relied on constructing the env to seed torch, it must call `set_seed` itself.** | See 1.4 |
| **`delivered_mask`** (his §5.2) | `info["delivered_mask"]` is an `(E, M)` bool, True at column `k` when package `k` was delivered this step. Package `k` corresponds to ground-truth label `k + 1`. `delivered_now` (count) is unchanged. | Asserted in the delivery test |
| **Flaky test** | `test_load_metrics_round_trips_a_root_of_runs` took an arbitrary `glob` result and then named that same run again, so the loader correctly raised "duplicate". It now uses explicit paths. The loader was right; the test was wrong. | Fixed |
| **VAST smoke test** | `tests/test_vast_smoke.py` trains `VASTSpatial` (real `QMixer`, grid and k-means) with a linear agent on fake-env batches: the loss must fall by 20% and gradients must reach both the agent and the mixer. This was the open "done when" for Set 4. | Done; passes |

### 1.3 Decisions of his that I agree with

- **Bootstrap through the time limit (his §2.1).** Respawning packages mean nothing ever really ends, and `t` is not in
  the observation, so zeroing the value at step 200 would give identical states different targets for a reason the
  policy cannot see. This is the standard treatment of time limits. My env needs no change: `info["truncated"]` still
  marks the limit, and the T+1 convention already supplies the state to bootstrap from.
- **`gt_coalitions` is observation-like (his §2.2).** The right moment for a contract change is before any run exists.
  The oracle is the ceiling reference and should not be silently wrong on the last step of every episode.

### 1.5 After the N=6 ladder (his latest message)

| Item | My response |
|---|---|
| **`env-coalition` (N=6 / M=4 coalition-critical task, 3 commits, unpushed)** | Merge the three new files: they modify nothing existing, so no current number can change. Report the results as a **pilot** in Future Work, not a results table (n = 1, as he says). **But** give the scripted ceilings from `coalition_gate.py` a place in the main text, because the biggest threat to the headline null is "the main task never rewards grouping" (a constant S matches a learned one there). That is a statement about the *task*, and a scripted partition-vs-swarm gap needs no learning to demonstrate. I have not seen the config or the gate output, so this is conditional on the gate showing partition matters. His pushback is welcome: the cost of 5 more seeds is a night, and I would not spend it on a result the plan already treats as exploratory. |
| **His edit to `aggregate.py`** | Adopted. It fixed the QMIX branch only; the "Full does not learn" branch still used the absolute 0.5, so at N=6 a healthy Full (0.26, above QMIX's 0.23) printed "suspect a bug". Now both use the scale-free threshold. Also: the budget guard now compares full and detached only (a QMIX budget mismatch no longer discards a valid contrast), ceilings are per team size, and the contrast metric is explicit so the ceiling comparison has matching units. |
| **`make_figures.py --ceiling`** (his open question) | Done: `--ceiling 12=2.88 6=0.75`. The defaults are `KNOWN_CEILINGS` with their provenance (`heuristic_ceiling.py`), because the safe behaviour should be the default; an unlisted team size falls back to the absolute threshold. Also `--paired-ci t|bootstrap`. |
| **Flaky `test_load_metrics_round_trips...`** | Already fixed in the `test_analysis.py` I sent in the Sync 1 round: `first = tmp_path / "synth_qmix_n12_s0" / "metrics.csv"` instead of the arbitrary `glob` result. His note suggests his repo's copy predates that. |
| **Still-open 5.1 (own `torch.Generator`) and 5.2 (`delivered_idx`)** | Both shipped and he confirmed they landed. His latest file lists them as open, so it looks like it was cut from the `env-coalition` branch before that merge. |
| **`delivery_bonus` 5 vs 25** | The repo (code default and both yamls) said 5; every run used 25. Both now say 25. |
| **t interval vs bootstrap** | `ladder_report.py` uses paired t; my figures used a percentile bootstrap. Now both are t by default. |

### 1.4 What I need from Abhishek

- **Run `tests/test_env_contract.py` first.** Four new tests check that layouts and respawns ignore the global RNG and
  that the env never touches it. That last claim is the one most likely to surprise me: VMAS might draw global
  randomness somewhere I did not read. A failure there is useful information, not a catastrophe.
- **Check the seeding order in the training loop** (the hidden side effect above). The paired Full/Detached comparison
  needs both variants to initialise networks identically, so `set_seed` must run before the networks are built and must
  not depend on the env having been constructed.
- **No new questions from me.** The open items are his: the training budget, the overhead threshold (1.5x vs 2.0x),
  evaluation episodes (16 vs 32), and the reward constants, all still open in `EXPERIMENT_PLAN.md` §10.

---

## 2. Files I own, and where they live

```
src/dc/envs/labels.py             contact + delivery geometry (pure functions, numpy or torch)
src/dc/envs/transport.py          the VMAS environment and its wrapper
src/dc/tools/physics_probe.py     physics tuning tool (python -m dc.tools.physics_probe)
src/dc/eval/ari.py                adjusted Rand index (numpy, no sklearn needed)
src/dc/eval/switch.py             switch rate and pair-flip rate
src/dc/eval/metrics.py            per-episode and per-eval-point aggregation
src/dc/eval/evaluator.py          record IO, metrics.csv merge, CLI
src/dc/membership/_xp.py          numpy/torch shim shared by the providers (private)
src/dc/membership/oracle.py       OracleProvider (ground-truth contact)
src/dc/membership/position.py     PositionClusterProvider (k-means / soft), GridProvider, grid helpers
src/dc/membership/random_s.py     RandomProvider (Dirichlet)
src/dc/membership/nearest.py      NearestPackageProvider
src/dc/mixers/vast.py             VASTSpatial + pure pooling helper (QMIX injected)
configs/algo/oracle.yaml  poscluster.yaml  random_s.yaml  nearest.yaml  vast_spatial.yaml
src/dc/analysis/aggregate.py      loading, scores, IQM + stratified bootstrap, paired diffs, diagnostics
src/dc/analysis/plots.py          every report figure and table (make_all)
src/dc/analysis/synthetic.py      invented metrics.csv data with planted scenarios (never results)
scripts/make_figures.py           CLI: --results <dir...> or --synthetic
configs/env/transport_n12.yaml    N=12, M=4, K=6
configs/env/transport_n24.yaml    N=24, M=8, K=12
tests/test_labels.py  test_env_contract.py  test_physics_probe.py  test_metrics.py  test_providers.py  test_analysis.py
```

`labels.py`, the whole `eval/` package, the whole `membership/` package and `vast.py`'s helpers
stay importable without torch.
`transport.py` imports torch and VMAS lazily, so CI without torch can still import it.

---

## 3. The environment

### 3.1 API (agreed)

```python
env = TransportEnv(spec, num_envs=128, device="cpu", seed=0, **physics)
data = env.reset()
data, reward, done, info = env.step(actions)      # actions: (E, N) ints in [0, 4]
```

- `data` holds the observation-like batch keys for the *current* state (`obs`, `state`,
  `positions`, `agent_features`, `avail_actions`) plus `gt_coalitions`. Shapes follow
  `Architecture.md` §8 minus the batch/time dims, so they are `(E, N, ...)`.
- `reward` and `done` are `(E, 1)`.
- `info` has `delivered_now` (E,) count, `delivered_total` (E,), `delivered_mask` (E, M) bool (package `k` is
  gt label `k + 1`) and `truncated` (E, 1). `truncated` marks the time limit; it is **not** a terminal state (section 1.1, #3).
- **All envs run synchronous 200-step episodes and reset together.** `done` is true for every
  env on the same step. `step` raises if you call it after the limit without `reset()`.
- `rollout_to_batch(env, horizon)` in `transport.py` shows the T / T+1 packing and is what the tests use.
  Observation-like keys get T+1 entries. `actions`, `rewards`, `dones`, `mask` get T.
  `gt_coalitions` is observation-like too, so it gets T+1 entries (contract change agreed in section 1.1, #8).
- The wrapper checks `spec` against the env and raises `ContractError` on any mismatch
  (`obs_dim`, `state_dim`, `x_dim=7`, `n_actions=5`).
- Device: I develop and test on CPU. `device.py` keeps MPS opt-in, and I never use it for the env.

### 3.2 Design decisions

| Decision | What I chose | Why / trade-off |
|---|---|---|
| **Base** | Fork of VMAS `transport`, VMAS 1.5.2, torch 2.15.0 on my machine | The plan says modify `transport`. I changed the scenario class, not VMAS itself. |
| **Actions** | 5 actions: stay, up, down, left, right | VMAS discrete mode is 3 per axis (9 total). I map our 5 to VMAS flat indices through a lookup table, which is how we keep `continuous_actions=False`. A test checks each direction moves agents the right way. |
| **Observation** | Own position and velocity (4 numbers) plus the **2 nearest packages**, 6 numbers each (offset to agent, offset to goal, package velocity). `obs_dim = 4 + 6k = 16` | Stock VMAS shows every package, which cannot fit `obs_dim=16` at M=4 and would grow with M. Partial observability is a deliberate choice, and it keeps `obs_dim` constant from N=12 to N=24. |
| **State** | Agent pos+vel, package pos+vel, goal pos. `state_dim = 4N + 4M + 2` (66 at N=12, 130 at N=24) | The `state_dim=24` in `base.yaml` was a placeholder, so I set it per env in my yaml. |
| **Agent features `x`** | position (2), velocity (2), offset to the nearest package (2), distance to it (1) = 7 | Matches `x_dim=7` and `Architecture.md` (never actions or utilities). The offset is `package - agent`. Note: `fake.py` uses the opposite sign, which is harmless since nothing compares them. |
| **`avail_actions`** | All ones | As the contract says for VMAS transport. |
| **Episode end** | Time limit only; `max_steps=None` in VMAS and the wrapper owns the counter | Packages respawn, so there is no natural terminal. The training target **bootstraps** through the limit (section 1.1, #3). |
| **Env randomness** | Own `torch.Generator` seeded from `seed`; reset layouts run in a forked global-RNG block seeded from it; global RNG restored afterwards. VMAS is no longer given `seed`. | Two paired runs must see identical layouts however many random numbers the networks use. Verified by the isolation tests on my M1 and on Abhishek's machine. |
| **Where game logic runs** | VMAS `post_step()`: progress, delivery, respawn | `post_step` runs after physics and before observations are built, so observations never show a stale package after a delivery. |
| **Delivery** | Package *centre* inside the goal circle (radius 0.15) | Deterministic and easy to test. Slightly stricter than VMAS's box-vs-circle overlap. |
| **Respawn** | Delivered package jumps to a random valid spot and its velocity, rotation and spin are zeroed. Rejection sampling over 16 candidates: not near the goal, not overlapping other packages. Agents are ignored. | Forces coalitions to re-form inside an episode. If no candidate is valid (rare) it falls back to the first one, which could overlap something. I did not measure how rare. |
| **Reward** | `shaping_factor * progress toward goal` + `delivery_bonus` per delivery − `collision_penalty` per overlapping agent pair. Defaults are now 100, 25, 0 (stock VMAS shaping and collision, plus a bonus of 25, **the value every grid run used**; the bonus is not tuned). Options in section 3.4. | Progress is re-baselined on respawn, so the teleport does not create a fake reward. The collision term was my own placeholder, cost about 8 per episode, and is now 0. |
| **Teams** | One goal per episode, random spawn; M = N/3 packages; each package a 0.15 × 0.15 box | Matches the plan. N=24 uses the same constants as N=12 and **has not been separately probed**. |

### 3.3 Ground-truth labels (what ARI is scored against)

`gt_coalitions[i] = k` (1-based) if agent *i*'s circle is within **0.02** of package *k*'s rotated box, else `0`.

- The distance is computed as agent-centre-to-box-boundary (a signed distance) minus the agent radius. It is negative when an agent sinks into the box, which soft collisions allow.
- Tie-break: the nearer package; an exact tie goes to the lowest index.
- The label at step *t* describes the state at *t* (before the action taken at *t*).
- The 0.02 threshold is my choice, not from the plan. Raising it makes "contact" more generous and ARI-contact scores more agents.

---

### 3.4 Reward options and curriculum (after Sync A)

**Why.** Sync A did not pass: QMIX learns to stand still. Abhishek's `heuristic_ceiling.py` ports VMAS's dribble
controller and delivers 2.38 of 4 packages per episode on the real physics, so the env supports the behaviour. His
diagnosis, which I accept: the reward is *deceptive*. Competent play scores about +276, standing still 0, and approaching a
package without first getting behind it about -172, and random exploration only ever produces the third case.

All options are opt-in and default to the stock behaviour, so existing runs are unchanged unless a config sets them.

| Option | What it does | Default | Caveat |
|---|---|---|---|
| **Stock constants** | `shaping_factor 100`, `collision_penalty 0`, `delivery_bonus 25` | now the code and yaml defaults | Bonus 25 is what every grid run used (the repo said 5 until this round, which would have misstated the runs). Abhishek's reason: delivery must dominate the shaping or agents farm the potential. I have not verified that mechanism; within one push journey a potential cannot be farmed (section 3.4). |
| **`agent_shaping_factor` (w2)** | Adds `-w2 * sum_i dist(agent_i, hit_i)` to the potential, where `hit_i` is the point behind agent i's nearest package, opposite the goal (`labels.hit_positions`). Pays agents for getting on the correct side of a package. Start near 10 (10% of `shaping_factor`). | 0 (off) | See "judgment calls" below. |
| **`shaping_gamma`** | `gamma * Phi(s') - Phi(s)` instead of `Phi(s') - Phi(s)`. | 1.0 (stock) | Exact policy invariance needs gamma equal to the learner's. Over one full push journey the discounted shaping is 68.1 under the stock form and 90.6 under the exact form, a 25% gap, so "provably doesn't move" is only approximate for the stock form. The exact form also pays `(1 - gamma) * Phi` per idle step (+3 per step at `Phi = 300`), which changes every logged return. |
| **Curriculum** | `TransportEnv.set_package_spawn_radius(r)`: reset and respawned packages land within `r` of the goal. `curriculum_fallbacks` counts packages the ring had no room for. | None (arena-wide) | Runtime-only on purpose: call it on the **training** env only. The evaluation env must stay at full difficulty or returns are not comparable. All methods must share the same schedule. |
| **`info["reward_*"]`** | `reward_package`, `reward_agent`, `reward_bonus`, `reward_collision`, each `(E,)`; they sum to the reward. | always present | Lets the loop log what each term contributes. |

**Judgment calls and honest caveats**

- **Respawn re-baselining.** The shaping is not a pure potential difference across a respawn: the teleport jump is zeroed for
  both the package term and the agent term. If it were not, a delivery would be charged for the package (and for the crew's
  hit positions) jumping far away, roughly -3 * w2 for the agent term. The consequence is that a delivery earns about
  `shaping_factor * distance travelled` plus the bonus, an effectively larger delivery reward that scales with the (exogenous)
  spawn distance. No loop can farm it, since the spawn point is not controllable, but it is not the textbook
  invariance either. This applies to the current code as well, not only to the new option.
- **Research-validity cost of the agent term.** It pays everyone for standing near their nearest package, which hands
  spatial grouping to the reward that **all** methods optimise. That can shrink the Full-vs-Detached gap, because
  structure-only grouping becomes a better predictor of return. All methods share it, so it is not unfair, but the report must
  say so, and a curriculum-only run is the clean comparison.
- **Curriculum radii.** Measured with a numpy replica of the sampler: at radius 0.6, 2% of N=12 worlds need the arena-wide
  fallback and 36% of N=24 worlds do; at 0.8 it is 0.2% and 10%; below about 0.5 the N=24 ring cannot hold 8 packages. With the
  fallback, every placement stayed valid (no overlaps, inside the arena, off the goal). Use at least 0.6 for N=12 and 0.8 for N=24.
- **Nothing here is tuned.** `w2` and the radius schedule need short probe runs; I have no evidence yet for any value.

**Evidence.** In numpy: `hit_positions` equals the dribble heuristic's `hit_pos` to 1e-12 on random data (including the
package-on-goal case), and torch/numpy parity has a gated test. The sampler statistics above come from the numpy replica. **Run on my M1, all pass:**
`tests/test_reward.py` (the potential property tests: approaching pays exactly the distance closed, a back-and-forth loop nets
zero, a respawn does not charge the crew, the gamma form pays `(1-gamma)*Phi`; plus curriculum placement, respawn, RNG isolation and
bad arguments). The ring-capacity statistics are still numpy-replica numbers, not measured on the real env.

## 4. Physics tuning (Set 2)

### 4.1 What the probe showed

The placeholder VMAS defaults cannot work. Package speed fits one formula, and I checked it
against all 15 entries of the first probe table:

```
speed (units/step) = 0.04 * u * k / (mass + k)        no friction, u = agent_u_multiplier
```

Interpretation (my inference from the fit): each agent applies force `u`, each pusher adds its own mass of 1 to the load,
and linear drag caps the speed. Consequences:
- Agent force is the real speed cap, not package mass. At the default `u = 0.6` no package can ever move faster than 0.024 units/step (42 steps per unit).
- This physics is smooth and concave in the number of pushers. Three pushers beat two by at most 1.5×, so a coalition of 3 is not actually *required*.

### 4.2 The three candidates and my choice

Estimated steps to carry a package 1 unit (from the probe runs on my machine):

| Config | k=1 | k=2 | k=3 | Notes |
|---|---|---|---|---|
| **A**: `u=1.2`, mass 8, no friction | 188 | 104 | 76 | Smooth gradient, but weak 2→3 gain (1.4×). |
| **B**: `u=2.0`, mass 3, friction 0.93 | 200 | 103 | **47** | **Chosen.** 3 is 2.2× faster than 2 and 4× faster than 1. |
| **C**: `u=2.0`, mass 3, friction 1.27 | 200 | 106 | 68 | Weaker threshold effect than B. |

**Chosen constants (in both yaml files):** `agent_u_multiplier=2.0`, `package_mass=3.0`, `package_friction=0.93`.
They are now also the **code defaults** in `transport.py`; before, a bare `TransportEnv(spec)` silently built the placeholder
physics this probe ruled out. `physics_probe`'s "friction off" rows now pass `package_friction=None` explicitly for that reason.

`package_friction` is a knob I added to `transport.py`. It sets VMAS's Coulomb-style `linear_friction`
on packages, so a package only moves once `k * u > friction * mass`. **This is a deviation from "stock physics"**:
the plan asks for "1–2 agents move it slowly, 3 clearly faster", and linear physics cannot deliver that. Config A is
the fallback if the hard threshold hurts early learning.

### 4.3 Things the probe cannot tell us

- **A single pusher is not stuck under friction.** I predicted it would be, and it was not: k=1 creeps at about 0.005 units/step (200 steps per unit), identical for both friction values. My explanation is that VMAS applies friction only once something is moving, so the package gets a small kick every step. The explanation is consistent with the numbers but I did not isolate it. In practice it is what we want: some progress signal at k=1, but nothing that delivers.
- **k=4 is not meaningful.** A 0.15-wide face is touched by at most 3 agents. The probe queues extra agents behind the front rank, and they transmit force poorly (k=4 came out slower than k=3). Effective coalition size on one face is therefore about 3.
- **Tunneling:** at `u=2.0` a free agent moves 0.08 units/step. A test (`test_a_full_speed_agent_does_not_tunnel_through_a_package`) passes, but it covers one head-on case only.
- **The probe is an empty-arena straight push.** It says nothing about off-centre pushes, agents arriving at different times, or whether any learner can find the behaviour. The real go/no-go is the QMIX run at Sync A.

---

## 5. The evaluator (Set 3)

### 5.1 What you need to know to produce records

Per evaluation episode, build an `EvalRecord` and call `write_record(record, run_dir)`:
- `assignments` (T, N) int: the argmax over the K+1 slots of `S` for each agent and step. Column 0 is background.
  For QMIX and VDN, fill with `-1`.
- `gt_coalitions` (T, N) int: from the env's `data["gt_coalitions"]` at each of the T steps (the T states the actions were taken in, not the final T+1 state).
- `in_contact` (T, N) bool: `gt_coalitions > 0`.
- `episode_return`, `packages_delivered` (the env's `info["delivered_total"]` at the last step), plus run identifiers.
  Optional: `meta["deliveries"]`. With `info["delivered_mask"]` each delivery can now be keyed by package index.

File layout: `<run_dir>/eval/step_<9-digit env_step>/ep_<3-digit idx>.npz`, no pickles, numpy only.

Afterwards: `python -m dc.eval.evaluator experiments/<run_id>`. It takes a fraction of a second per evaluation point (16 episodes × 200 steps × 12 agents).

### 5.2 Decisions and judgment calls

| Decision | What I chose | Why / trade-off |
|---|---|---|
| **ARI implementation** | Plain numpy, not sklearn | No dependency at train time. It matches `sklearn.adjusted_rand_score` to 1e-16 on 5,000 random cases, including degenerate partitions. A test compares them whenever sklearn is installed. |
| **ARI (contact)** | Only agents in contact; per step; steps with fewer than 2 such agents are skipped | As the plan specifies. Background is ignored because "touching nothing" has no true group to recover. |
| **ARI (all agents)** | Everyone; "no contact" is its own true cluster, background slot its own predicted cluster | As the plan specifies. |
| **Averaging** | Per-episode mean over scored steps, then mean over episodes (every episode weighs the same); episodes with no scored step are dropped; none at all gives an empty cell | **The plan does not say**, so this is my call. Pooling over all steps would weight longer or busier episodes more. Easy to change in `metrics.py`. |
| **Std and means** | `return_std` is the sample std (ddof=1) across episodes | One episode gives 0.0. |
| **ARI is coarse** | At a step where every contact agent touches the *same* package the true partition is one cluster, so ARI is 1 or 0 | Correct but noisy early in episodes. Prefer per-step curves over only the mean. |
| **Switch rate** | Mean fraction of agents whose argmax slot changes between consecutive steps (all agents, including background) | The spec metric. Slot labels are arbitrary, so a pure relabelling counts as a false switch, which is the caveat from the plan. |
| **`pair_flip_rate`** | Fraction of agent *pairs* whose "same coalition?" answer flips per step | Relabelling-invariant, so a high switch rate can be diagnosed as real regrouping vs label churn. **Not a `metrics.csv` column**, since the schema is frozen. It is available for `summary.json`. |
| **No-membership methods** | `-1` in `assignments` leaves the ARI and switch columns empty | A 0 would be read as "bad grouping". |
| **`metrics.csv` merge** | Keep every value the trainer wrote; always recompute `ari_contact`, `ari_all`, `switch_rate`; fill other columns only if empty; refuse files with columns outside the schema; idempotent | Avoids two writers fighting over one file. |
| **Success criterion mapping** | "At most 1 switch per agent per 50 steps while static" equals `switch_rate <= 0.02` over static stretches | Not computed automatically, since "static stretch" needs delivery events. |

### 5.3 Not done

- **"Regroup within 10 steps after a delivery"** (in ≥ 80% of events) is not implemented. It needs a precise definition of "regroup". The delivery events are now available (`delivered_mask`, section 1.2), so the data is no longer the blocker.
- No `summary.json` writer yet; its schema is not defined anywhere.

---

## 6. Controls and VAST-spatial (Set 4)

### 6.1 Shared conventions

Every control is a `MembershipProvider`: keyword-only `forward(p, x, h, s, gt, k_slots, mask)` returning
`S` of shape `(B, T, N, K+1)`, float32, rows summing to 1, column 0 = background. `h`, `s` and `mask` are
ignored by all of them; `S` is valid even on padded steps, so downstream masking works as usual. Only the
oracle reads `gt`, and a test checks that no other provider changes its output when `gt` is removed.
All providers are **parameter-free**, so target networks need no copy for them.

I wrote the providers duck-typed over numpy and torch (same approach as `labels.py`), through the small
`membership/_xp.py` shim. The reason: CI has no torch, and I could verify the math in numpy. The torch
paths are covered by gated tests that I could not run in my sandbox (section 8).

### 6.2 Decisions per control

| Control | What I chose | Why / trade-off |
|---|---|---|
| **Oracle** | One-hot of `gt`: label `k` goes to slot `k`, label 0 to background. Slots `M+1..K` stay empty. `check=True` validates the label range (costs a device sync; set `False` in the hot loop). | K = N/2 > M = N/3 guarantees every package a slot. This is the ceiling control. `gt` is T+1 like the other state keys, so align it `[:, :-1]` online and `[:, 1:]` on the target side. |
| **Position clustering** | Deterministic k-means per step: farthest-point init starting at agent 0, then 10 Lloyd steps, empty clusters keep their old centre. `mode="soft"` softens with an RBF over the centre distances (`tau=0.1`, **untuned**). Column 0 stays empty. | No RNG, so paired runs and tests are reproducible. Per-step clustering means slot *labels* can flicker between steps. That is harmless to the mixer (shared `g`) but inflates `switch_rate`; read `pair_flip_rate` alongside it. |
| **Grid** | `GridProvider`: hard assignment to K fixed map regions, `grid_shape(K)` = most-square factorisation (6 -> 3x2, 12 -> 4x3). Arena `[-1, 1]^2`, outliers clamped into border cells. | Not in the original control list; added because VAST needs slots with a stable meaning (below). |
| **Random S** | Dirichlet(alpha=1.0) over all K+1 columns, so background gets about 1/(K+1) of the mass like every slot. `mode="iid"` (default) draws fresh noise every step; `mode="episode"` draws once per episode so groups are random but static. | The plan says "random memberships (e.g., Dirichlet)". `iid` is pure noise; `episode` is closer to VAST's random sub-teams, so both are available. `alpha` is kept at 1.0 because float32 Dirichlet with tiny alpha can underflow. Torch path uses torch's *global* RNG (seed with `set_seed`); the numpy path has its own seeded generator. |
| **Nearest package** | Providers get `x` but not package identity, so identity is recovered from geometry: `target = p + offset_sign * offset` is the nearest package's position, and agents share a group when their targets agree within `tol=1e-4`. Groups are numbered by their lowest-index member and capped at K. `radius` (default `None`) optionally sends far agents to background. | Needs no contract change. It reads `x` columns 4:6 (offset) and 6 (distance), which is a layout assumption. The sign convention now matches everywhere (section 1.1, #11). Nearest is by *centre* distance, whereas the ground-truth label uses *edge* distance, so the two can differ slightly in the real env. |

### 6.3 VAST-spatial (done)

- **What it is:** hard spatial sub-teams, sub-team value = plain sum of members' utilities, then QMIX over the K values.
  K = N/2 sub-teams, the same K as ours; that is my assumption, VAST itself does not fix K.
- **Assignment default is `grid`, not k-means.** QMIX's hypernetwork weights are per input position, so slot `c`
  must mean the same thing at every step. A fixed grid cell does; a per-step k-means index is an arbitrary
  permutation. `assignment="kmeans"` is available. EXPERIMENT_PLAN §10 lists grid-vs-k-means as open; this is my
  recommendation, not a decision. Using k-means would likely handicap VAST for a reason unrelated to its idea.
- **QMIX is injected** and resolved by `VASTSpatial.build` / `build_vast_spatial`, which call
  `QMixer(n_agents=K, state_dim=...)`. The real constructor matches, so no change was needed.
  `n_agents` means "number of inputs": it is K here and N for the flat baseline.
- `forward` mirrors `CoalitionMix`: `(q_sel, h, x, s, p, *, gt, mask, detach, temperature)` returning `(Q_tot, S, aux)`,
  with `h, x, gt, mask, detach, temperature` ignored. It returns a one-hot `S` so the evaluator reads assignments like for
  any other method.
- IGM still holds (non-negative sums into a monotone QMIX).
- The mixer has parameters, so unlike the providers it needs a target copy and a Polyak update.
- **Evidence:** Abhishek's `tests/test_mixers.py` builds it with the real `QMixer` and checks shapes, that `S` rows sum
  to 1, and `dQ_tot/dq_i >= 0`. My `tests/test_vast_smoke.py` adds that it *learns* (loss falls, gradients reach both the
  agent and the mixer). It has not yet been trained inside the real loop.

### 6.4 Configs

`configs/algo/{oracle,poscluster,random_s,nearest}.yaml` follow the dotted-path convention in `work_division.md`
(membership target + `CoalitionMix` mixer). A test resolves every membership target in them and builds the provider.
`vast_spatial.yaml` names `dc.mixers.vast:build_vast_spatial`. Whether your loader calls `target(**args)` for
membership and `target(spec, **args)` for the mixer was confirmed by Abhishek (section 1.1, #10). `detach` is irrelevant for the
controls, since nothing trains `S`; I left it `false`.

---

## 7. Analysis and figures (Set 5)

### 7.1 What it produces and how to run it

```bash
python scripts/make_figures.py --synthetic --out figures/synthetic      # invented data, watermarked
python scripts/make_figures.py --results experiments --out figures/results
```

Ten figures and six tables (`dc.analysis.plots.make_all`): learning curves (return, packages), IQM with CIs (return,
packages), paired Full - Detached, ARI curves, ARI vs return, switch rate, diagnostics, scaling gap; tables for IQM,
paired differences, success criteria, overhead, the Section 8 reading, and per-run diagnostics. If some methods have
no data yet, it renders what it can and reports what it skipped and why, so the same command works on partial results.
Everything made from `--synthetic` carries a SYNTHETIC watermark; those are invented curves, never results.

### 7.2 Decisions and judgment calls

| Decision | What I chose | Why / trade-off |
|---|---|---|
| **No run-time `rliable`** | IQM and the stratified bootstrap are about 30 lines of numpy. A test checks my IQM equals `rliable.metrics.aggregate_iqm` wherever `rliable` imports. | `rliable.library` needs `arch`, which fails to import on pandas 3.x (checked in a sandbox). Your `.[analysis]` install would pull pandas 3, and the failure would only show up when figures are first built. The report can still say IQM and stratified bootstrap CIs follow Agarwal et al. (2021). |
| **Score per run** | Mean of the last **5** evaluations (`--last-k`) | The plan says "the last few". 5 of 50+ evaluations is my choice; it is a flag. |
| **IQM** | Per team size (bootstrap over seeds), plus a pooled panel | The pooled panel min-max normalises scores within each team size, because N=24 returns are on a larger scale. The normalisation range comes from whatever methods are present, so pooled values shift as methods are added; use that panel for ranking, not for absolute numbers. |
| **CIs** | 95% percentile bootstrap, 2000 resamples (10000 for paired differences). Each method gets its own random stream, so adding a method never changes another method's interval. | Percentile CIs from 5 seeds undercover somewhat (my coverage test needs only 80% hits at nominal 95% for that reason). |
| **Paired Full - Detached** | Paired on `(n_agents, seed)`; default interval is the **paired t interval**, with per-seed dots, a wins count, and `se` and `mde` columns. `method="bootstrap"` and `n_comparisons` (Bonferroni) are options. | Changed from the percentile bootstrap, which undercovers at n = 5 (my own caveat) and **disagreed with `scripts/ladder_report.py`**, which prints t intervals: a report must not show two CIs for one contrast. A sign test with 5/5 wins gives p = 0.0625, so no two-sided test can reach 0.05; the dots let a reader judge. |
| **Success criterion 1** | Met on a team size if the paired CI lies entirely above 0, for return or packages | A literal reading of the plan. Written to `success_criteria.csv/.md`. |
| **Saturation flag** | At 50% of training: TD gradient below 0.1 of its peak so far **and** mean max membership at least 0.95. Parameters of `diagnostics_summary`. | **Heuristic thresholds that I picked**, not from the plan. They encode the Section 8 row "TD gradient collapses early and memberships go to 1 early". |
| **Section 8 reading** | `null_result.md` suggests one of five readings per team size, in this order: environment problem, method bug, Full beats Detached, saturation, healthy null | **A suggestion for a human, not a verdict.** "Learns" is `min_delivered_frac` (0.25) times a **per-team-size scripted ceiling** (`KNOWN_CEILINGS`: 6 -> 0.75, 12 -> 2.88, from `heuristic_ceiling.py`), applied to both the QMIX check and the Full check. A team size with no known ceiling falls back to the absolute 0.5. The contrast is refused when full and detached had different budgets (Abhishek's `budget_skew`). It cannot see ARI between Full's and Detached's groupings (that needs the dumped records), so the healthy-null row says to check that separately. |
| **Overhead** | Per run: last `wall_clock_s` / last `env_step`; median over seeds; ratio to QMIX at the same team size | Valid only within one machine, and only if `wall_clock_s` is cumulative training time (confirmed, section 1.1, #12). |
| **Plot plumbing** | `matplotlib.figure.Figure` directly, no pyplot | No global backend state, so it works headless and in tests. |

### 7.3 What the analysis assumes about `metrics.csv` (for Abhishek)

Confirmed by Abhishek (section 1.1, #12). Concretely: `algo` is one of the nine names in that question (colours and labels key on them;
unknown names still plot, in a neutral colour); `(n_agents, seed)` pairs Full with Detached, so they need the same
seeds; one row per evaluation; empty cells for metrics a method cannot report (QMIX has no ARI); and the loader
**rejects** columns outside `METRICS_COLUMNS` and duplicate `(run_id, env_step)` rows rather than guessing.

### 7.4 Not done

- **Secondary success criteria are not automated.** The ARI figure draws the 0.5 target line, but there is no table for
  "at most 1 switch per agent per 50 steps while static" or "regroup within 10 steps after a delivery" (the latter needs
  `meta["deliveries"]`, which he will emit, now keyable by package index).
- **No figure for "do reward-shaped groups differ from spatial clusters?"** and no ARI(Full, Detached). Both need the
  dumped evaluation records, not `metrics.csv`.
- **The Section 2 analysis questions** ("when does reward shaping help": larger teams, more frequent respawns) need runs
  that vary those factors; the code handles team size but nothing varies respawn frequency yet.
- **Only PNG output was exercised** (`--fmt pdf/svg` are untested).

---

### 7.5 For the report: what the intervals do and do not support

These come from recomputing Abhishek's reported 5-seed paired t intervals; they are statistical limits of the design, not
disagreements with his numbers.

**Multiplicity.** `ladder_report.py` prints 11 contrasts per snapshot, each at an uncorrected 95%. Only the Full-vs-Detached
contrast was a pre-specified primary criterion; the rest are exploratory. Widening every interval to a Bonferroni level over 11
contrasts (t = 5.75 instead of 2.78 at df = 4):

| contrast (2M, n = 5) | reported 95% CI | Bonferroni CI |
|---|---|---|
| qmix - vdn | [+0.045, +0.345] | [-0.115, +0.505], no longer excludes 0 |
| random_s - qmix | [+0.248, +0.587] | [+0.066, +0.768], **still excludes 0** |
| uniform_s - qmix | [+0.136, +0.549] | [-0.084, +0.770], no longer excludes 0 |
| soft - hard | [+0.012, +0.348] | [-0.168, +0.528], no longer excludes 0 |

So of the "robust" findings only the random-S gain over flat QMIX is robust to the number of looks. Bonferroni is conservative,
so the honest wording is "exploratory, not corrected for multiple comparisons".

**Power.** The Full-vs-Detached interval at 2M is +0.018 [-0.384, +0.419]. Its half-width is 0.40 packages per episode, **54% of the
N=6 scripted ceiling** (0.75). The standard error is 0.145, so the minimum effect detectable at 80% power is about **0.54
packages per episode, 72% of the ceiling**. Five seeds can therefore only detect very large effects.

- "Null" is the right word for Full vs Detached; "irrelevant" (membership content) and "falsified" (softness) are too strong. A
  CI of +-0.35 around 0 cannot exclude effects of 40% of the ceiling.
- A defensible sentence: "we found no effect of the TD gradient on grouping and could not have detected one smaller than about
  half a package per episode."
- "The architecture works and the hypothesis doesn't" is supported only in its first half (the random-S gain). The second half is
  "not supported at this power".
- The null reading in `null_result.md` now appends an UNDERPOWERED note whenever the CI half-width exceeds 25% of the ceiling
  (it needs the contrast on `packages_delivered` to compare like with like units).

## 8. What is verified and what is not

**Verified (ran on real VMAS on my machine):**
- Real rollouts pass `validate_batch` at N=12 and N=24; no NaNs over a 30-step random rollout.
- Action directions, contact labels, delivery counting and package respawn behave as designed; the time limit is the only `done`.
- Physics tables in section 4 are measured, not estimated.
- ARI is numerically identical to sklearn; hand-computed cases pass for ARI, switch rate and the metrics aggregation.
- **Set 4, numpy path (run in a sandbox without torch):** every provider on the fake env at N=12 and N=24 returns the
  right shape, float32, non-negative, rows summing to 1; the oracle equals the one-hot of `gt` and uses background exactly
  where nothing is touched; k-means (hard and soft) recovers planted blobs exactly (ARI = 1), is deterministic and
  translation invariant, and survives duplicate points; the grid maps cell centres to distinct fixed slots; random S uses
  background like any column and honours `iid`/`episode`/seed; nearest recovers planted groups, honours the sign and the
  radius, and on the fake env matches ground truth on contact agents exactly (ARI = 1.0); sub-team pooling conserves the total.

- **Set 5 (sandbox, synthetic data only):** all 10 figures and 6 tables render with nothing skipped, on pandas 2.3.3 and
  3.1.1 (the pandas 2.3.3 run also treats FutureWarnings as errors). I looked at six of the figures by eye. The statistics are
  checked against hand cases (IQM trimming, per-stratum resampling, CI coverage, an IQM equal to `rliable`'s on pandas 2.3.3), and
  the analysis finds each **planted** scenario: a Full > Detached effect, a null, saturation, and an environment failure.
  Paired CIs are tighter than unpaired ones when seeds are shared, as designed.

- **By Abhishek on his machine** (WSL2, Python 3.12, torch 2.15 cpu, pandas 3.1.2, numpy 2.5.5, a newer stack than I
  tested on): my Sets 1 to 5 pass apart from the one flaky test (now fixed); my 9 torch-gated provider tests ran and
  passed; the real VMAS env tests still pass after the T+1 change; `VASTSpatial` with the real `QMixer` passes his tests.

**Not verified:**
- **Anything about learning.** Every test so far checks mechanics (shapes, potentials, RNG, geometry), not whether a learner
  benefits. Whether the agent potential or the curriculum makes QMIX leave "stand still" is exactly what the probes decide, and
  none has run. The curriculum ring-capacity numbers come from a numpy replica of the sampler.
- **Set 5 on real data.** The synthetic curves are my invention, so layout, scale and the thresholds in section 7.2 have
  never met a real `metrics.csv`. Expect to retune the saturation thresholds and probably some axis choices.
- **Any method inside the real training loop.** That loop does not exist yet.
- Choice of `tau=0.1` for soft clustering and of the grid default; neither has been tuned or compared.
- That QMIX (or anything) can learn on this physics. That is the Sync A go/no-go.
- Reward constants. They are placeholders.
- N=24 physics. It was constructed and stepped, but never probed.
- Determinism of respawns under a fixed seed. The test checks reset positions only, and respawn uses torch's global RNG (relevant for paired Full-vs-Detached runs).
- How often respawn falls back to an invalid position.
- Behaviour on GPU or MPS. I only use CPU for the env.

---

## 9. Known limitations and risks

- **Hard threshold risk:** under friction a lone agent makes little progress, so early exploration depends on three agents meeting at a package. The plan's fallbacks apply: a small approach reward (risk: hovering), a light-package curriculum, a longer ε decay, or switching to config A.
- **Spatial bias in ground truth:** contact is purely geometric, so the oracle control and the contact ARI favour spatially compact groups, which is also what the detached ablation learns. This is inherent to the plan, not a bug.
- **Coalition size ceiling:** about 3 agents fit on one face of a package, so larger coalitions only help if they push from several faces.
- **Five seeds is thin.** Percentile bootstrap CIs undercover at n = 5 and the pooled IQM panel depends on which methods
  are present. The figures show per-seed dots and curves so readers can see this; the write-up should not lean on a CI
  that only just excludes 0.
- **Per-step control labels flicker.** Position clustering, nearest and iid random S relabel slots between steps, which
  inflates `switch_rate` without any real regrouping. Compare them using ARI and `pair_flip_rate`.
- **Controls inherit the spatial bias** of the ground truth and of the detached ablation. The oracle, nearest and
  position controls all favour spatially compact groups, so small gaps between them are expected.
- **Observation sees only the 2 nearest packages.** An agent far from any package gets little information about the others.

---

## 10. What comes next (my side)

1. **Choose the reward once, then run the grid.** A reward change invalidates every Sync A run, and the must-run grid is
   about 33 machine-hours, so the plan is short (~13 minute) probes first: stock constants (Abhishek's run in progress),
   plus the agent potential, plus the curriculum, then freeze. The options are in section 3.4. The scripted baseline I
   started is dropped; `scripts/heuristic_ceiling.py` answers the same question on real physics (2.38 of 4 delivered).
2. **Set 6: unpaired runs at N=12** on the M1 (VDN, random S, nearest, position clustering). Needs his training loop.
3. **Run the analysis on the first real `metrics.csv`** and retune what the synthetic data could not tell me (thresholds,
   axis ranges).
4. Define "regroup after a delivery" precisely and add it to the evaluator, now that deliveries can be keyed by package.

## 11. How to run and test my side

```bash
python -m pytest -q -rs                                   # whole suite; 0 skipped once sklearn is installed
python -m dc.tools.physics_probe --u-mult 2.0 --masses 3 --frictions 0.93 1.27 --pushers 0 1 2 3
python -m dc.eval.evaluator experiments/<run_id>          # after eval records are dumped
python -m pytest tests/test_providers.py -q -rs           # Set 4; torch-gated tests run only with torch
python -m pytest tests/test_analysis.py -q -rs            # Set 5; about 20 s; needs pandas + matplotlib
python -m pytest tests/test_env_contract.py tests/test_vast_smoke.py -q -rs   # new this round; needs torch + vmas
python scripts/make_figures.py --synthetic --out figures/synthetic
```

Use `python -m pytest`, not bare `pytest`. On my machine bare `pytest` resolved to a pyenv shim outside the venv and silently skipped every torch and VMAS test.

---

## Update log

*(Updated after every set, with code and tests.)*

- **Set 1 (env):** `labels.py`, `transport.py`, env contract tests, N=12/N=24 configs.
- **Set 2 (physics):** `physics_probe.py`; chose `u=2.0`, mass 3, friction 0.93 (config B); added the `package_friction` knob.
- **Set 3 (evaluator):** `ari.py`, `switch.py`, `metrics.py`, `evaluator.py`, `test_metrics.py`.
- **Set 4 (controls):** the four providers, `GridProvider`, `vast.py` (QMIX injected, unfinished), five algo yamls,
  `test_providers.py`. New open questions 8 to 11. Added section 6; sections after it renumbered.
- **Set 5 (analysis):** `aggregate.py`, `plots.py`, `synthetic.py`, `scripts/make_figures.py`, `test_analysis.py`. New open
  questions 12 to 14. Added section 7; sections after it renumbered. Found and avoided an `rliable`/pandas 3 import failure.
- **Sync 1 (answers from `abhishek.md`):** all 14 questions resolved; agreed bootstrap-through-timeout and the T+1
  `gt_coalitions` contract. Rewrote section 1 (questions became a record of resolutions). Added env RNG isolation (his
  §5.1, extended to reset layouts and the VMAS global-seed side effect), `delivered_mask` (his §5.2), a fix for my flaky
  `test_load_metrics_round_trips_a_root_of_runs`, and `tests/test_vast_smoke.py`. VAST-spatial is now complete. The new
  torch-side tests passed on my M1 and on his machine.
- **Post-Sync A (reward):** added opt-in `agent_shaping_factor`, `shaping_gamma` and the curriculum setter, `info["reward_*"]`
  parts, `labels.hit_positions`, `tests/test_reward.py`. Changed the code defaults to the chosen physics and stock reward
  constants (a bare `TransportEnv(spec)` no longer builds the ruled-out placeholder physics), fixed the probe's
  "friction off" rows for that, and rewrote both env yamls. Dropped my scripted baseline in favour of
  `heuristic_ceiling.py`. Abhishek's reconstructed `transport_n12.yaml` matched mine on every substantive constant. These changes passed on my M1
  (full suite 264 passed, 1 skipped).
- **Post-ladder:** adopted and extended his `aggregate.py` change (scale-free per-size ceilings on both learning checks, pair-only
  budget guard, explicit contrast metric, UNDERPOWERED note); paired intervals now default to the t interval to match
  `ladder_report.py`, with `se`, `mde` and Bonferroni (`n_comparisons`); `make_figures.py --ceiling` and `--paired-ci`; `uniform_s`
  added to the plots; `delivery_bonus` aligned to 25 in code and yamls; new `tests/test_null_result.py` (22 tests); added
  sections 1.5 and 7.5 (multiplicity and power for the report).
