# AI Usage Statement

**Course:** CS839 — Advanced Topics in Reinforcement Learning (University of Wisconsin--Madison)  
**Project:** DynaCoalition  
**Authors:** Akhil Arya (`aarya7@wisc.edu`), Abhishek Sharma (`sharma347@wisc.edu`)  
**Tools Used:** Claude Code (Anthropic), Gemini (Google)

---

## Overview

We used AI coding and writing assistants (primarily **Claude Code** and **Gemini**) as productivity tools during brainstorming, implementation, debugging, plotting, and report revision. All research questions, experimental controls, architectural decisions, interpretation of results, and final edits were made by us.

## How We Used AI Tools

### 1. Brainstorming and Literature Synthesis
- **What AI helped with:** Comparing value-factorization papers (VAST, GoMARL, HYGMA, QMIX, QPLEX) to sharpen our research question, checking mathematical notation for the `CoalitionMix` operator, and brainstorming candidate explanations when `oracle` matched `uniform_s`.
- **What we owned:** Choosing the core research question (*should the TD reward signal decide who groups with whom?*), designing the `oracle` vs. `uniform_s` control ladder, and verifying every citation and claim against the original papers.

### 2. Implementation and Testing
- **What AI helped with:** Drafting boilerplate PyTorch modules, YAML configuration files, unit/contract tests (`pytest`), and diagnostic logging scripts via Claude Code.
- **What we owned:** Defining the interface contracts (`src/dc/contracts.py`), reviewing all generated code, running and debugging the 359-test suite, and catching subtle bugs—such as the single-timestep empty-slot probe that initially made $\phi_k$ look inactive, and the `$k_{\text{eff}}$` logging bug.

### 3. Experiments, Diagnostics, and Plotting
- **What AI helped with:** Writing Python scripts to parse `experiments/*/metrics.csv`, compute across-seed statistics, and generate publication-ready matplotlib figures for the final report and presentation.
- **What we owned:** Designing and running all training sweeps, validating the transport task with scripted non-learning policies (`assign` vs. `swarm` and `partition`), catching the unmatched-horizon error on flat QMIX at 4M steps, and deciding to report a controlled negative result rather than cherry-picking mid-curve gaps.

### 4. Report Writing and Editing
- **What AI helped with:** Proofreading LaTeX formatting, tightening prose, checking numerical consistency between `report.tex` and our experiment logs (`decisions/abhishek.md` and `metrics.csv`), and preparing this documentation and the updated `README.md`.
- **What we owned:** The technical narrative, all tables and numbers, the honest assessment of limitations (seed count, $N=6$ scale, `cap = N/2 = 3` confound), and final approval of every sentence submitted.

## Verification Policy

We treated all AI-generated code and prose as untrusted drafts:
1. Every code change was verified against our `pytest` suite and checked on real environment rollouts.
2. Every number in the final report was checked against logged `metrics.csv` / `summary.json` artifacts and our decision logs.
3. No experimental results, metrics, or citations were fabricated or accepted without verification.