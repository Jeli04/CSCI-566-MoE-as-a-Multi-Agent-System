"""Plot how routing clusters in a role-probe run: problems by segment (PCA) and experts by who uses them.

Usage: python3 scripts/plot_role_clusters.py runs/role-probe-codecontests_roles-<job>
Writes cluster_problems.png and cluster_experts.png into the run directory. Needs numpy, scipy,
matplotlib and torch (to read the saved profiles); no GPU.
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
import torch

run = sys.argv[1]
ev = torch.load(f"{run}/eval_profiles.pt")
segs = ev["segments"]
E = ev["eval_profiles"].double().numpy()  # [problems, segments, layers, routed experts]
n_layers, n_exp = E.shape[2], E.shape[3]
uniform = 1.0 / n_exp
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
COLOR = {"programmer": "#2a78d6", "tester": "#eb6834", "samples": "#1baf7a", "statement": "#b5b3ab", "planner": "#b5b3ab"}
LABEL = {"programmer": "Programmer", "tester": "Tester", "samples": "Samples (statement's example tests)",
         "statement": "Statement", "planner": "Planner"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "white"})

# 1) Problems: each problem's routing for one segment (all layers), sqrt-transformed, projected with PCA.
X = np.concatenate([np.sqrt(E[:, s].reshape(len(E), -1)) for s in range(len(segs))])
y = np.repeat(np.arange(len(segs)), len(E))
Xc = X - X.mean(0)
_, sv, vt = np.linalg.svd(Xc, full_matrices=False)
xy = Xc @ vt[:2].T
var = sv[:2] ** 2 / (sv ** 2).sum()
fig, ax = plt.subplots(figsize=(7.5, 6.5))
for name in ("statement", "planner", "samples", "programmer", "tester"):
    pts = xy[y == segs.index(name)]
    ax.scatter(pts[:, 0], pts[:, 1], s=9, alpha=0.55, color=COLOR[name], linewidths=0)
for text, names in (("Programmer", ["programmer"]), ("Tester + Samples", ["tester", "samples"]),
                    ("Statement + Planner (prose)", ["statement", "planner"])):
    pts = xy[np.isin(y, [segs.index(n) for n in names])]
    ax.annotate(text, (pts[:, 0].mean(), pts[:, 1].max()), xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=11, fontweight="bold", color=INK)
ax.legend(handles=[Patch(color=COLOR[n], label=LABEL[n]) for n in ("programmer", "tester", "samples")] +
          [Patch(color=COLOR["statement"], label="Statement and Planner")], frameon=False, loc="lower right")
ax.set_xlabel(f"PC1 ({var[0]:.0%} of variance)")
ax.set_ylabel(f"PC2 ({var[1]:.0%} of variance)")
ax.set_title(f"Each dot: one problem's routing for one segment ({len(E)} held-out problems, all 16 layers)",
             fontsize=11, color=INK, loc="left")
ax.grid(color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{run}/cluster_problems.png", dpi=150)

# 2) Experts: per layer, experts any segment uses above 1/127, clustered (Ward) on how their use splits
#    across segments. Cells show each expert's share of use per segment; the left strip marks its lean.
order_cols = ["statement", "planner", "programmer", "tester", "samples"]
cols = [segs.index(c) for c in order_cols]
M = E.mean(0)  # [segments, layers, experts]
P, T = segs.index("programmer"), segs.index("tester")
LEAN = {"tester": "#eb6834", "programmer": "#2a78d6", "shared": "#1baf7a", "low": "#e1e0d9"}
fig, axes = plt.subplots(4, 4, figsize=(15, 19))
for l, ax in enumerate(axes.flat):
    used = np.where((M[:, l] >= uniform).any(0))[0]
    prof = M[cols][:, l, used].T
    rel = np.log2(prof / prof.mean(1, keepdims=True))
    Z = linkage(rel, method="ward")
    order = leaves_list(Z)
    clusters = fcluster(Z, t=4, criterion="maxclust")[order]
    share = (prof / prof.sum(1, keepdims=True))[order]
    p, t = M[P, l, used][order], M[T, l, used][order]
    lean = np.where((t >= 2 * p) & (t >= uniform), "tester",
                    np.where((p >= 2 * t) & (p >= uniform), "programmer",
                             np.where((p >= uniform) | (t >= uniform), "shared", "low")))
    ax.imshow(share, aspect="auto", cmap="Greys", vmin=0, vmax=0.7, extent=(0, len(cols), len(used), 0))
    for i, k in enumerate(lean):
        ax.add_patch(plt.Rectangle((-0.45, i + 0.08), 0.35, 0.84, color=LEAN[k], clip_on=False))
    for i in np.where(np.diff(clusters) != 0)[0]:
        ax.axhline(i + 1, color="white", linewidth=3)
    ax.set_xlim(-0.5, len(cols))
    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels(["Stmt", "Plan", "Prog", "Test", "Samp"], fontsize=9)
    ax.set_yticks(np.arange(len(used)) + 0.5)
    ax.set_yticklabels([f"E{e}" for e in used[order]], fontsize=7, family="monospace")
    ax.tick_params(length=0)
    n_t = int((lean == "tester").sum()); n_p = int((lean == "programmer").sum())
    ax.set_title(f"Layer {l}: {n_t} Tester-, {n_p} Programmer-leaning", fontsize=10, color=INK, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
fig.legend(handles=[Patch(color=LEAN["tester"], label="Tester-leaning (Tester ≥ 2× Programmer)"),
                    Patch(color=LEAN["programmer"], label="Programmer-leaning (Programmer ≥ 2× Tester)"),
                    Patch(color=LEAN["shared"], label="Shared by Programmer and Tester"),
                    Patch(color=LEAN["low"], label="Mostly used by other segments")],
           loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.985), fontsize=10)
fig.suptitle("Experts clustered by which segments use them. Darker cell = larger share of that expert's use. "
             "White lines separate the 4 clusters; the left strip marks Programmer vs Tester lean.",
             y=0.997, fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(f"{run}/cluster_experts.png", dpi=130)
print("wrote", f"{run}/cluster_problems.png", f"{run}/cluster_experts.png")
