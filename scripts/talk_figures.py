"""Figures for the lightning talk. All data from the completed v4 @ bonus-25 ladder."""
import csv, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figures/talk"
os.makedirs(OUT, exist_ok=True)

# dataviz reference palette, categorical slots 1-5 (validated, light mode)
C = {"oracle": "#257de0", "full": "#f47230", "detached": "#00b894",
     "uniform_s": "#f2a600", "qmix": "#ee7fac"}
LABEL = {"oracle": "oracle (perfect)", "full": "full (reward-trained)",
         "detached": "detached (proximity)", "uniform_s": "constant (no info)",
         "qmix": "flat QMIX (no groups)"}
PATH = {
    "oracle": "experiments/probe_v4_b25/oracle/oracle_n6_s0/metrics.csv",
    "full": "experiments/probe_v4_b25/full/full_n6_s0/metrics.csv",
    "detached": "experiments/probe_v4_b25/detached/detached_n6_s0/metrics.csv",
    "uniform_s": "experiments/probe_v4_b25/uniform_s/uniform_s_n6_s0/metrics.csv",
    "qmix": "experiments/v4_2x2/b25_mass/qmix_n6_s0/metrics.csv",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 15, "axes.titlesize": 19,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.dpi": 200,
})


def load(arm):
    r = list(csv.DictReader(open(PATH[arm])))
    x = np.array([float(a["env_step"]) for a in r]) / 1e6
    y = np.array([float(a["packages_delivered"]) for a in r])
    return x, y


def smooth(y, w=7):
    if len(y) < w:
        return y
    k = np.ones(w) / w
    pad = np.r_[np.full(w // 2, y[0]), y, np.full(w // 2, y[-1])]
    return np.convolve(pad, k, "valid")[: len(y)]


def style(ax, ylab, title, sub=None):
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", pad=34, fontweight="bold")
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=13,
                color=MUTED, va="bottom")
    ax.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def declutter(items, gap):
    """items: list of (y, payload). Nudge y apart by at least `gap`, keep order."""
    items = sorted(items, key=lambda t: t[0])
    ys = [t[0] for t in items]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < gap:
            ys[i] = ys[i - 1] + gap
    return [(ys[i], items[i][1], items[i][0]) for i in range(len(items))]


def curves(arms, fname, title, sub):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ends = []
    for a in arms:
        x, y = load(a)
        ax.plot(x, y, color=C[a], lw=1, alpha=0.18)
        ys = smooth(y)
        ax.plot(x, ys, color=C[a], lw=2.5, solid_capstyle="round")
        ends.append((float(ys[-1]), (a, float(x[-1]))))
    for ly, (a, lx), oy in declutter(ends, 0.19):
        ax.plot([lx, lx + 0.22], [oy, ly], color=C[a], lw=1.2, alpha=0.6,
                solid_capstyle="round")
        ax.text(lx + 0.28, ly, LABEL[a], color=C[a], fontsize=13.5,
                fontweight="bold", va="center", ha="left")
    style(ax, "packages delivered / episode", title, sub)
    ax.set_xlim(0, 6.5)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.margins(y=0.12)
    fig.savefig(f"{OUT}/{fname}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", fname)


curves(["full", "detached"], "fig6_registered.png",
       "Reward-trained vs proximity-trained grouping",
       "v4, 4M steps, seed 0 — final 2.20 vs 2.12 deliveries/episode")

curves(["uniform_s", "qmix", "full", "oracle", "detached"], "fig7_ladder.png",
       "Every arm lands in the same place",
       "v4, 4M steps — from zero grouping information to perfect ground truth")

# ---- slide 8: ARI ----
ari = {}
for arm in ("full", "detached", "uniform_s"):
    rows = []
    for sd in sorted(glob.glob(f"experiments/probe_v4_b25/{arm}/{arm}_n6_s0/eval/step_*")):
        step = int(os.path.basename(sd).split("_")[1])
        v = []
        for f in sorted(glob.glob(os.path.join(sd, "ep_*.npz"))):
            d = np.load(f, allow_pickle=True)
            asg, gt, con = d["assignments"], d["gt_coalitions"], d["in_contact"].astype(bool)
            if asg.min() < 0:
                continue
            sys.path.insert(0, "src")
            from dc.eval.ari import stepwise_ari
            from dc.eval.metrics import mean_ignoring_nan
            v.append(mean_ignoring_nan(stepwise_ari(gt, asg, con)))
        v = [z for z in v if z == z]
        if v:
            rows.append((step / 1e6, float(np.mean(v))))
    ari[arm] = np.array(rows)

fig, ax = plt.subplots(figsize=(11, 5.6))
u = ari["uniform_s"]; floor = float(np.mean(u[int(len(u) * 0.75):, 1]))
ax.axhline(floor, color=MUTED, lw=2, ls=(0, (6, 4)))
ax.text(4.3, floor, f"constant matrix = no information ({floor:.2f})",
        color=MUTED, fontsize=13.5, va="center", ha="left")
ax.axhline(1.0, color=C["oracle"], lw=2, ls=(0, (6, 4)))
ax.text(4.3, 1.0, "oracle = perfect match (1.00)", color=C["oracle"],
        fontsize=13.5, va="center", ha="left", fontweight="bold")
_e = []
for arm in ("full", "detached"):
    x, y = ari[arm][:, 0], ari[arm][:, 1]
    ax.plot(x, y, color=C[arm], lw=1, alpha=0.18)
    ys = smooth(y)
    ax.plot(x, ys, color=C[arm], lw=2.5, solid_capstyle="round")
    _e.append((float(ys[-1]), (arm, float(x[-1]))))
for ly, (arm, lx), oy in declutter(_e, 0.09):
    ax.plot([lx, lx + 0.22], [oy, ly], color=C[arm], lw=1.2, alpha=0.6)
    ax.text(lx + 0.28, ly, LABEL[arm], color=C[arm], fontsize=13.5,
            fontweight="bold", va="center", ha="left")
style(ax, "match with true grouping (ARI)",
      "The learned groups drift toward no information",
      "v4 — agreement between learned coalitions and which package each robot touches")
ax.set_xlim(0, 6.5); ax.set_ylim(0, 1.14); ax.set_xticks([0,1,2,3,4])
fig.savefig(f"{OUT}/fig8_ari.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote fig8_ari.png")

# ---- slide 8b: the collapse ----
ARMS = ["oracle", "full", "detached"]
TITLES = {"oracle": "oracle\n(perfect grouping)", "full": "full\n(reward-trained)",
          "detached": "detached\n(proximity-trained)"}
fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.5))
fig.subplots_adjust(top=0.66, bottom=0.16, left=0.07, right=0.98)
for ax, arm in zip(axes, ARMS):
    sd = sorted(glob.glob(f"experiments/probe_v4_b25/{arm}/{arm}_n6_s0/eval/step_*"))[-1]
    occ = np.zeros((6, 6)); nd = []
    for f in sorted(glob.glob(os.path.join(sd, "ep_*.npz"))):
        a = np.load(f, allow_pickle=True)["assignments"]
        nd += [len(set(a[t])) for t in range(a.shape[0])]
        for i in range(6):
            for k in range(6):
                occ[i, k] += np.sum(a[:, i] == k)
    occ = occ / occ.sum(axis=1, keepdims=True)
    ax.imshow(occ, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    ax.set_title(TITLES[arm], fontsize=15, fontweight="bold", pad=12)
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(["bg", "1", "2", "3", "4", "5"], fontsize=11)
    ax.set_yticklabels([f"r{i+1}" for i in range(6)], fontsize=11)
    ax.set_xlabel("coalition slot", fontsize=12, labelpad=8)
    ax.text(0.5, -0.30, f"{np.mean(nd):.1f} teams in use per step",
            transform=ax.transAxes, ha="center", fontsize=14,
            fontweight="bold", color=TEXT)
    for sp in ax.spines.values():
        sp.set_color(GRID)
axes[0].set_ylabel("robot", fontsize=12)
fig.text(0.05, 0.965, "The learned grouping collapses to one team",
         ha="left", va="top", fontsize=21, fontweight="bold", color=TEXT)
fig.text(0.05, 0.895, "most-likely coalition slot per robot at 4M steps  \u2014  darker = more of the episode",
         ha="left", va="top", fontsize=13.5, color=MUTED)
fig.savefig(f"{OUT}/fig8b_collapse.png", facecolor="white")
plt.close(fig)
print("wrote fig8b_collapse.png")
