# DynaCoalition

**CS839 (Advanced Topics in Reinforcement Learning) — University of Wisconsin--Madison**  
**Authors:** Akhil Arya (`aarya7@wisc.edu`), Abhishek Sharma (`sharma347@wisc.edu`)

DynaCoalition is a QMIX variant that places a soft, state-dependent coalition membership matrix $S \in \mathbb{R}^{N \times (K+1)}$ inside a monotone value mixer so that temporal-difference (TD) gradients train who groups with whom. We evaluate it on a 6-agent VMAS transport task with explicit crew-size stiction requirements (`[1, 2, 3, 3]`) against a controlled ladder of membership providers (`oracle`, `uniform_s`, `detached`, `full`, and flat `qmix`).

---

## 1. Environment Setup

Python 3.10+ is recommended.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install the package and core dev dependencies (numpy, pytest, pyyaml, etc.)
pip install -e ".[dev]"

# 3. Install PyTorch (choose the build matching your hardware)
# For CUDA GPU:
pip install torch --index-url https://download.pytorch.org/whl/cu121
# For Apple Silicon (M1/M2/M3) or CPU-only:
pip install torch

# 4. Install training and analysis dependencies (VMAS, scikit-learn, matplotlib, rliable)
pip install -e ".[train,analysis]"
```

Verify the installation by running the test suite:

```bash
pytest -q
```

All contract, mixer, environment, and membership-provider tests (359 tests) should pass.

---

## 2. Repository Layout

```text
DynaCoalition/
├── configs/
│   ├── base.yaml                  # Shared default hyperparameters
│   ├── algo/                      # Algorithm & membership-provider configs
│   │   ├── qmix.yaml              # Flat QMIX baseline
│   │   ├── vdn.yaml               # Flat VDN baseline
│   │   ├── full.yaml              # Learned soft memberships (linear mixer)
│   │   ├── full_sa.yaml           # Learned soft memberships (superadditive mixer, cap=N/2)
│   │   ├── detached.yaml          # Stop-gradiented memberships (structure losses only)
│   │   ├── oracle.yaml            # Ground-truth contact partition (linear mixer)
│   │   ├── oracle_sa.yaml         # Ground-truth contact partition (superadditive mixer)
│   │   ├── uniform_s.yaml         # Constant 1/(K+1) partition (linear mixer)
│   │   ├── uniform_s_sa.yaml      # Constant 1/(K+1) partition (superadditive mixer)
│   │   └── random_s.yaml, nearest.yaml, poscluster.yaml, vast_spatial.yaml
│   └── env/                       # Environment configs
│       ├── transport_coalition_v4_obsB.yaml  # Main 6-agent task (42-dim obs, distance-sorted)
│       ├── transport_coalition_v4.yaml       # Earlier 6-agent task
│       └── transport_n12.yaml, transport_n24.yaml, transport_fast.yaml
├── src/dc/                        # Core implementation (agents, mixers, providers, envs, trainer)
│   ├── contracts.py               # Frozen tensor-shape and logging contracts
│   └── envs/fake.py               # Synthetic contract-shaped environment for fast tests
├── experiments/                   # Logged training runs (config.yaml, metrics.csv, summary.json)
│   ├── obs_ladderB/               # Main seed-0 runs (up to 4.9M / 6M steps)
│   ├── seed_ladder/               # Multi-seed oracle vs. uniform_s runs (seeds 1, 2)
│   ├── sa_ladder/                 # Superadditive mixer runs (full_sa, oracle_sa, uniform_s_sa)
│   └── grid/                      # 5-seed fast-grid sweep
├── figures/                       # Generated plots and replay GIFs
├── report/                        # Final LaTeX report (report.tex, refs.bib)
├── decisions/                     # Experiment and engineering decision logs
└── AI_Usage.md                    # Documentation of AI tool usage
```

---

## 3. How to Run the Code

### A. Run Unit and Contract Tests

```bash
pytest -q
```

### B. Train an Agent (Main Experiments)

Training is driven by combining `configs/base.yaml`, an environment config (`configs/env/*.yaml`), and an algorithm config (`configs/algo/*.yaml`). Check `pyproject.toml` or `scripts/` for the exact CLI wrapper name if installed as a console script, or invoke the training module directly:

```bash
# Main 6-agent transport task (full observability, distance-sorted packages):
# 1. Flat QMIX baseline (matched 6M horizon)
python -m dc.train \
  --env configs/env/transport_coalition_v4_obsB.yaml \
  --algo configs/algo/qmix.yaml \
  --seed 0 \
  --total-steps 6000000 \
  --out experiments/repro/qmix_n6_s0

# 2. Oracle vs. Uniform control pair (3M steps, run across seeds 0, 1, 2)
for SEED in 0 1 2; do
  python -m dc.train \
    --env configs/env/transport_coalition_v4_obsB.yaml \
    --algo configs/algo/oracle.yaml \
    --seed $SEED \
    --total-steps 3000000 \
    --out experiments/repro/oracle_n6_s${SEED}

  python -m dc.train \
    --env configs/env/transport_coalition_v4_obsB.yaml \
    --algo configs/algo/uniform_s.yaml \
    --seed $SEED \
    --total-steps 3000000 \
    --out experiments/repro/uniform_s_n6_s${SEED}
done

# 3. Learned memberships: linear mixer (full) vs. superadditive + tightened cap (full_sa)
python -m dc.train \
  --env configs/env/transport_coalition_v4_obsB.yaml \
  --algo configs/algo/full.yaml \
  --seed 0 \
  --total-steps 6000000 \
  --out experiments/repro/full_n6_s0

python -m dc.train \
  --env configs/env/transport_coalition_v4_obsB.yaml \
  --algo configs/algo/full_sa.yaml \
  --seed 0 \
  --total-steps 4500000 \
  --out experiments/repro/full_sa_n6_s0
```

> **Note on CLI flags:** Run `python -m dc.train --help` (or inspect `scripts/` in the repo) to see all supported flags, including `--device cuda|cpu|mps`, `--num-envs`, and checkpoint resume options.

Each run writes:
- `config.yaml` — resolved configuration for exact reproducibility
- `metrics.csv` — greedy evaluation every 10k steps (16 episodes): deliveries, episode return, ARI, slot-collapse diagnostics, and losses
- `summary.json` — final-window summary metrics

### C. Quick Smoke Test (CPU / Fast Check)

To verify the full training loop end-to-end in under a minute on CPU:

```bash
python -m dc.train \
  --env configs/env/transport_fast.yaml \
  --algo configs/algo/full.yaml \
  --seed 0 \
  --total-steps 20000 \
  --out experiments/smoke_test
```

### D. Compiling the Final Report

```bash
cd report
pdflatex report.tex
bibtex report
pdflatex report.tex
pdflatex report.tex
```

The report expects the figures (`figure1_architecture.png`, `fig_seed_variance.png`, `fig_matched_horizon_6m.png`, and `fig_collapse_vs_reward.png`) to be present in `../figures/`.

---

## 4. Key Design and Reference Docs

| File | Description |
|---|---|
| [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) | Research question, motivation, and project history |
| [Architecture.md](Architecture.md) | Equations, tensor shapes, interfaces, and bug checklist |
| [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) | Environment design, baselines, controls, and evaluation protocol |
| [CONCEPTS_PRIMER.md](CONCEPTS_PRIMER.md) | Background notes on QMIX, MinCutPool, VAST, VMAS, and statistics |
| [RELATED_WORK_NOTES.md](RELATED_WORK_NOTES.md) | Verified notes on related papers |
| [AI_Usage.md](AI_Usage.md) | Disclosure of how Claude Code and Gemini were used |