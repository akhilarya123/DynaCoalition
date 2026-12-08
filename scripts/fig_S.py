"""The real S matrices, four arms, at 4M steps."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open("results/probe_v4_b25/_derived/S_matrices.json"))
ORDER = [("oracle", "ORACLE"), ("full", "FULL"), ("detached", "DETACHED"), ("uniform_s", "CONSTANT")]
TEXT, MUTED, GRID = "#191919", "#666666", "#d8d8d8"

fig, axes = plt.subplots(1, 4, figsize=(13.0, 2.55))
fig.subplots_adjust(top=0.86, bottom=0.13, left=0.045, right=0.995, wspace=0.26)
for ax, (key, lab) in zip(axes, ORDER):
    S = np.array(D[key]["snapshot"])
    ax.imshow(S, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    for i in range(S.shape[0]):
        for k in range(S.shape[1]):
            v = S[i, k]
            if v >= 0.10:
                ax.text(k, i, f"{v:.2f}".lstrip("0"), ha="center", va="center",
                        fontsize=7.4, color="white" if v > 0.55 else TEXT)
    ax.set_title(lab, fontsize=13, fontweight="bold", color=TEXT, pad=9)
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(["bg", "1", "2", "3", "4", "5"], fontsize=8)
    ax.set_yticklabels([f"r{i+1}" for i in range(6)], fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color(GRID)
fig.savefig("figures/talk/fig5_S.png", facecolor="white", dpi=200)
print("wrote figures/talk/fig5_S.png")
