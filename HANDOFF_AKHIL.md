# Runs for Akhil — tiers 4 and 5

Abhishek is running tiers 1–3 on his machine. This file is tiers 4–5.
Pick the section matching your core count. **Read "Before you start" first.**

**What Abhishek is running, so you don't duplicate it:**

| tier | what | why |
|---|---|---|
| 1 | `qmix` extended 4M -> 6M | Flat QMIX had **not** converged when we stopped it — still climbing +0.84 deliveries/1M while every coalition arm had flattened at ~2.4. Until this finishes we **cannot** claim our method beats the baseline. It may turn out CoalitionMix just converges faster to a *lower* ceiling. |
| 2 | `oracle` + `uniform_s`, seeds 1 and 2 | n=3 on the headline negative (perfect partition ≈ no partition) with the **linear** mixer. Your tier 4 is the same comparison with the **superadditive** mixer — together they make a 2x2. |
| 3 | `nearest`, `poscluster`, `random_s`, `detached` at obsB | A dose–response curve: partition quality (ARI) on x, deliveries on y, across providers spanning ARI 0 to 1. If the slope is zero across 8 points, that is the single strongest figure in the report. |

So: **he covers the linear-mixer row, you cover the superadditive row.** If you
run out of time, the two `oracle_sa` / `uniform_s_sa` seeds are the priority —
without them that row stays at n=1 and the 2x2 is lopsided.

---

## Where the context is

Everything is on `main`. Start here, in this order:

| what | where |
|---|---|
| **The full research log.** Sections 3.38–3.40 cover the last three days. | `decisions/abhishek.md` (read 3.39 and 3.40 first — they explain *why* these runs exist) |
| The mixer being tested | `src/dc/mixers/coalition_mix.py` (docstring at the top is the equation) |
| The `quadratic` term these runs are about | same file, `MonotoneSlotNet.forward` |
| What each arm means | `configs/algo/*.yaml` — every file has a comment saying why it exists |
| The environment | `configs/env/transport_coalition_v4_obsB.yaml` |
| Launcher | `scripts/runctl.sh` (header explains pause/stop/resume) |
| Results so far | `results/obs_ladderB/` (3.39) and `results/sa_ladder/` (3.40) |
| Tests for the new code | `tests/test_superadditive.py` |

**One-paragraph summary of where we are.** We built a transport task that
provably needs coalitions (scripted gate: correct assignment beats swarm 1.79x).
We then found that giving the value mixer a *perfect* partition (`oracle`)
performs identically to giving it a *constant* one (`uniform_s`). We audited the
architecture and killed six candidate explanations by measurement. We fixed the
two real defects we found (a near-linear slot head, and a cap that permitted
4-of-6 agents in one coalition). The membership collapse broke — ARI went
0.149 -> 0.242 and "all agents in one slot" went 64% -> 16% — and task
performance did not move at all. **Every result so far is a single seed.** That
is the main weakness, and these runs fix it.

---

## Before you start

```bash
git pull origin main
python -m pytest tests/ -q          # expect: 359 passed, 1 skipped
```

If the tests do not pass, stop and tell Abhishek — do not launch.

**Check your RAM, it matters more than cores.** Each run holds 1.4–1.7 GB.
```bash
free -g        # look at the "available" column
```
Divide available GB by 2 and that is your **max concurrent runs**. On Abhishek's
11 GB box the limit is 5. If you exceed it the machine swaps and everything
gets *slower*, not faster. This is the single easiest way to waste the night.

**Always set `PYTHONPATH`** and use plain `python` — never `python -I`, which
silently drops `PYTHONPATH` and gives a confusing import error:
```bash
export PYTHONPATH=$PWD/src
```

---

## If you have 16 cores

Six runs, two batches of three, 5 threads each. ~12 hours total.

**Batch A — start now:**
```bash
cd /path/to/DynaCoalition
export PYTHONPATH=$PWD/src

SEED=1 ENVCFG=configs/env/transport_coalition_v4_obsB.yaml \
ROOT=experiments/seed_ladder PIDFILE=experiments/seed_ladder/.pids_A \
ARMS="oracle_sa uniform_s_sa full_sa" STEPS=3000000 \
TH_ORACLE=5 TH_UNIFORM=5 TH_FULL=5 \
scripts/runctl.sh start
```

**Batch B — only after Batch A finishes** (~5–6h; check with the status command
below). Note this one is seed 2 for two arms and seed 1 for `full`:
```bash
SEED=2 ENVCFG=configs/env/transport_coalition_v4_obsB.yaml \
ROOT=experiments/seed_ladder PIDFILE=experiments/seed_ladder/.pids_B \
ARMS="oracle_sa uniform_s_sa" STEPS=3000000 \
TH_ORACLE=5 TH_UNIFORM=5 \
scripts/runctl.sh start

SEED=1 ENVCFG=configs/env/transport_coalition_v4_obsB.yaml \
ROOT=experiments/seed_ladder PIDFILE=experiments/seed_ladder/.pids_C \
ARMS="full" STEPS=3000000 TH_FULL=5 \
scripts/runctl.sh start
```

---

## If you have 8 cores (likely)

**Do tier 4 only — skip `full` and `full_sa`.** Six runs would take ~24h and
not finish. Four runs at 4 threads, two at a time, is ~12 hours.

**Batch A — start now:**
```bash
cd /path/to/DynaCoalition
export PYTHONPATH=$PWD/src

SEED=1 ENVCFG=configs/env/transport_coalition_v4_obsB.yaml \
ROOT=experiments/seed_ladder PIDFILE=experiments/seed_ladder/.pids_A \
ARMS="oracle_sa uniform_s_sa" STEPS=3000000 \
TH_ORACLE=4 TH_UNIFORM=4 \
scripts/runctl.sh start
```

**Batch B — after Batch A finishes (~6h):**
```bash
SEED=2 ENVCFG=configs/env/transport_coalition_v4_obsB.yaml \
ROOT=experiments/seed_ladder PIDFILE=experiments/seed_ladder/.pids_B \
ARMS="oracle_sa uniform_s_sa" STEPS=3000000 \
TH_ORACLE=4 TH_UNIFORM=4 \
scripts/runctl.sh start
```

If you only get through Batch A, that is still useful — it takes the key
comparison from n=1 to n=2. Finishing `oracle_sa` and `uniform_s_sa` at BOTH
seeds matters far more than adding `full`.

---

## Monitoring and control

```bash
# progress (point PIDFILE at whichever batch is live)
ROOT=experiments/seed_ladder PIDFILE=experiments/seed_ladder/.pids_A \
  scripts/runctl.sh status

# need your machine back? instant, free, nothing lost, NOT reboot-proof
ROOT=experiments/seed_ladder PIDFILE=experiments/seed_ladder/.pids_A \
  scripts/runctl.sh pause
ROOT=... PIDFILE=... scripts/runctl.sh continue

# before shutting down or travelling (checkpoints survive; 'resume' restarts)
ROOT=... PIDFILE=... scripts/runctl.sh stop
```

`pause` keeps the RAM. If you need the *memory* back, use `stop` — you lose at
most ~25k steps since the last checkpoint (3–5 minutes of work).

---

## What to send back

Just the metrics, they are small:
```bash
git add results/seed_ladder && git commit -m "seed runs" && git push
```
`experiments/` is hundreds of MB of checkpoints — **do not commit it**.
`scripts/archive_daemon.sh` copies metrics into `results/` automatically; if it
is not running, copy `metrics.csv`, `config.yaml` and `summary.json` by hand.

Message Abhishek with the step count each arm reached, even if unfinished.

---

## The one number that matters

`oracle_sa` minus `uniform_s_sa` in deliveries, late in training.

- 3.39 (linear mixer) gave **0.00** — a perfect partition was worth nothing.
- 3.40 (this mixer) gave **+0.10 to +0.21**, but on one seed and only +0.09 on
  an independent 32-episode evaluation.

If that gap survives at seeds 1 and 2, it is the project's positive result. If
it vanishes, the negative result gets much stronger. **Both outcomes are
genuinely useful — please do not stop a run early because it "looks bad."**
