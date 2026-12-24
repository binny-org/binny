import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, to_hex

from binny.analysis import bin_pairs
from binny.nz import nz_model
from binny.style import cmap, pastelize
from binny.tomography import build_tomography_from_spec

z = np.linspace(0.0, 3.0, 601)
nz = nz_model("smail", z, z0=0.5, alpha=2.0, beta=1.5)

tomo = build_tomography_from_spec(
    z=z,
    nz=nz,
    tomo_spec={
        "kind": "photoz",
        "bins": {
            "scheme": "equipopulated",
            "n_bins": 5,
        },
        "uncertainties": {
            "scatter_scale": 0.05,
        },
        "normalize_bins": True,
    },
)

selections = {
    "Cartesian": bin_pairs(tomo),
    "Mean redshift ordering": bin_pairs(
        tomo,
        where="mean_z[0] < mean_z[1]",
    ),
    "Median separation > 0.3": bin_pairs(
        tomo,
        topology="upper",
        where="median_z[1] - median_z[0] > 0.3",
    ),
    "Overlap ≤ 0.2": bin_pairs(
        tomo,
        topology="upper",
        where="overlap() <= 0.2",
    ),
}

keys = list(tomo.bin_indices)
n = len(keys)

colors = ListedColormap(["#f1eff3", pastelize(to_hex(cmap(0.0)), 0.35)])

fig, axes = plt.subplots(
    2,
    2,
    figsize=(6.2, 6.2),
    layout="constrained",
)

for ax, (title, pairs) in zip(axes.flat, selections.items(), strict=True):
    selected = set(pairs)

    mask = np.array(
        [[(i, j) in selected for j in keys] for i in keys],
        dtype=int,
    )

    ax.imshow(
        mask,
        origin="upper",
        cmap=colors,
        vmin=0,
        vmax=1,
    )

    ax.set_title(f"{title}\n{len(pairs)} pairs", fontsize=14)

    ax.set_xticks(range(n), keys)
    ax.set_yticks(range(n), keys)
    ax.tick_params(labelsize=11)

    ax.set_xlabel("Second bin $j$", fontsize=12)
    ax.set_ylabel("First bin $i$", fontsize=12)

    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)

    ax.grid(False)
    ax.grid(which="minor", color="k", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

plt.show()
