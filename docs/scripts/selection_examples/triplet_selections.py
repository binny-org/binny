import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, to_hex

from binny.analysis import bin_combinations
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

selections = [
    (
        "Cartesian",
        bin_combinations(tomo, order=3),
    ),
    (
        "Nondecreasing",
        bin_combinations(
            tomo,
            order=3,
            topology="nondecreasing",
        ),
    ),
    (
        "Ordered means",
        bin_combinations(
            tomo,
            order=3,
            topology="nondecreasing",
            where="mean_z[0] < mean_z[1] < mean_z[2]",
        ),
    ),
]

keys = list(tomo.bin_indices)
n = len(keys)

colors = ListedColormap(["#f1eff3", pastelize(to_hex(cmap(0.0)), 0.35)])

fig, axes = plt.subplots(
    len(selections),
    n,
    figsize=(11.5, 7.5),
    sharex=True,
    sharey=True,
    layout="constrained",
    squeeze=False,
)

for row, (name, combinations) in enumerate(selections):
    selected = set(combinations)

    for col, k in enumerate(keys):
        ax = axes[row, col]

        mask = np.array(
            [[(i, j, k) in selected for j in keys] for i in keys],
            dtype=int,
        )

        ax.imshow(
            mask,
            cmap=colors,
            origin="upper",
            vmin=0,
            vmax=1,
        )

        ax.set_xticks(range(n), keys)
        ax.set_yticks(range(n), keys)

        ax.tick_params(labelsize=10)

        ax.set_xticks(
            np.arange(n + 1) - 0.5,
            minor=True,
        )

        ax.set_yticks(
            np.arange(n + 1) - 0.5,
            minor=True,
        )

        ax.grid(False)

        ax.grid(
            which="minor",
            color="k",
            linewidth=0.6,
        )

        ax.tick_params(
            which="minor",
            bottom=False,
            left=False,
        )

        if row == 0:
            ax.set_title(f"$k={k}$", fontsize=13)

        if col == 0:
            ax.set_ylabel(
                f"{name}\n{len(combinations)} tuples\n$i$",
                fontsize=11,
            )

        if row == len(selections) - 1:
            ax.set_xlabel("$j$")

plt.show()
