import sys, glob, os, numpy as np
sys.path.insert(0, "src")
from dc.eval.metrics import episode_metrics
from dc.contracts import EvalRecord
import dataclasses, inspect

def ari_for(run_dir):
    out = []
    for sd in sorted(glob.glob(os.path.join(run_dir, "eval", "step_*"))):
        step = int(os.path.basename(sd).split("_")[1])
        vals, dels = [], []
        for f in sorted(glob.glob(os.path.join(sd, "ep_*.npz"))):
            d = np.load(f, allow_pickle=True)
            asg = d["assignments"]; gt = d["gt_coalitions"]; con = d["in_contact"].astype(bool)
            if asg.min() < 0:      # qmix/vdn placeholder
                continue
            from dc.eval.ari import stepwise_ari
            from dc.eval.metrics import mean_ignoring_nan
            vals.append(mean_ignoring_nan(stepwise_ari(gt, asg, con)))
            dels.append(float(d["packages_delivered"]))
        v = [x for x in vals if x == x]
        if v:
            out.append((step, float(np.mean(v)), float(np.mean(dels))))
    return out

for arm in sys.argv[1:]:
    rd = f"experiments/probe_v4_b25/{arm}/{arm}_n6_s0"
    r = ari_for(rd)
    if not r:
        print(f"{arm}: no membership records"); continue
    print(f"\n######## {arm}   ({len(r)} evals)")
    print(f"{'step':>10} {'ARI':>7} {'deliv':>7}")
    for s, a, d in r[::6]:
        print(f"{s:>10,} {a:>7.3f} {d:>7.2f}")
    late = [x for x in r if x[0] > 0.75 * r[-1][0]]
    early = [x for x in r if x[0] < 0.25 * r[-1][0]]
    print(f"  early-quarter ARI {np.mean([x[1] for x in early]):.3f} "
          f"-> late-quarter ARI {np.mean([x[1] for x in late]):.3f}")
