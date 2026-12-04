# Grid results (fast setting, potential shaping, 2M steps)

Score per run = mean of the last 5 evaluations.

| method | seeds | packages mean | packages per seed | ARI(contact) | switch | k_eff |
|---|---|---|---|---|---|---|
| qmix | 5 | **0.225** | 0.31, 0.14, 0.06, 0.39, 0.23 | nan | nan | nan |
| full | 5 | **0.542** | 0.85, 0.75, 0.15, 0.29, 0.68 | 0.333 | 0.0605 | 3.00 |
| detached | 5 | **0.537** | 1.18, 0.24, 0.38, 0.28, 0.62 | 0.348 | 0.0000 | 2.00 |

## Paired Full - Detached, 5 shared seeds

| seed | full | detached | difference |
|---|---|---|---|
| 0 | 0.850 | 1.175 | -0.325 |
| 1 | 0.750 | 0.237 | +0.512 |
| 2 | 0.150 | 0.375 | -0.225 |
| 3 | 0.287 | 0.275 | +0.012 |
| 4 | 0.675 | 0.625 | +0.050 |

mean difference **+0.005**, Full wins 3/5 seeds
, sd 0.325

Reference on this setting: dribble heuristic 0.75 packages, do-nothing 0.00.

With 5 seeds a sign test cannot reach p < 0.05 even at 5/5, so read the per-seed
numbers and the spread, not a significance claim (EXPERIMENT_PLAN.md Section 6).
