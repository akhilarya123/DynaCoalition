"""Side-by-side arena frames from the v4 replays: the collapse, visible."""
import glob, os
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figures/talk"
TEXT, MUTED = "#191919", "#666666"
PANELS = [("oracle", "oracle\nperfect grouping", "3.0 teams per step"),
          ("full", "full\nreward-trained", "1.6 teams per step"),
          ("detached", "detached\nproximity-trained", "1.0 teams per step")]

def frame(arm, frac=0.55):
    g = sorted(glob.glob(f"figures/replay_v4/v4_{arm}_median_*.gif"))
    im = Image.open(g[0]); im.seek(int(im.n_frames * frac))
    a = np.asarray(im.convert("RGB"))
    h, w = a.shape[:2]
    # crop off the GIF's own caption (top) and its legend (right)
    return a[int(h * 0.125):, int(w * 0.02): int(w * 0.79)]


def legend_strip(arm="oracle", frac=0.55):
    g = sorted(glob.glob(f"figures/replay_v4/v4_{arm}_median_*.gif"))
    im = Image.open(g[0]); im.seek(int(im.n_frames * frac))
    a = np.asarray(im.convert("RGB"))
    h, w = a.shape[:2]
    return a[int(h * 0.12): int(h * 0.33), int(w * 0.79):]

fig = plt.figure(figsize=(13.2, 6.1))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.42], wspace=0.06,
                      top=0.74, bottom=0.10, left=0.03, right=0.99)
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
lax = fig.add_subplot(gs[0, 3]); lax.imshow(legend_strip()); lax.axis("off")
for ax, (arm, title, note) in zip(axes, PANELS):
    ax.imshow(frame(arm)); ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", color=TEXT, pad=10)
    ax.text(0.5, -0.04, note, transform=ax.transAxes, ha="center",
            fontsize=14, fontweight="bold", color=TEXT)
fig.suptitle("Same task, same step: who is grouped with whom",
             x=0.055, y=1.07, ha="left", fontsize=20, fontweight="bold")
fig.text(0.055, 1.005, "colour = coalition slot  ·  squares are packages, big circle is the goal",
         ha="left", fontsize=13, color=MUTED)
fig.savefig(f"{OUT}/fig8c_frames.png", bbox_inches="tight", facecolor="white", dpi=200)
print("wrote fig8c_frames.png")
