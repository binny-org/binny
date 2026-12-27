"""Illustrate index-separation selections of tomographic bin pairs."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, to_hex
from matplotlib.patches import Patch, Rectangle

from binny.analysis import bin_pairs
from binny.style import cmap, pastelize
from binny.tomography import build_tomography

z = np.linspace(0.0, 3.0, 501)
nz = z**2 * np.exp(-2.0 * z)

tomo = build_tomography(
    z,
    nz,
    np.linspace(0.0, 3.0, 10),
    method="deterministic",
)

keys = list(tomo.bin_indices)
n = len(keys)

distance = "abs(indices[0] - indices[1])"

selections = {
    "Adjacent": (f"{distance} == 1", r"d_{ij}=1"),
    "Tridiagonal": (f"{distance} <= 1", r"d_{ij}\leq 1"),
    "Pentadiagonal": (f"{distance} <= 2", r"d_{ij}\leq 2"),
    "Heptadiagonal": (f"{distance} <= 3", r"d_{ij}\leq 3"),
    "Nonadiagonal": (f"{distance} <= 4", r"d_{ij}\leq 4"),
    "Banded off-diagonal": (
        f"0 < {distance} <= 2",
        r"0<d_{ij}\leq 2",
    ),
}

fill = pastelize(to_hex(cmap(0.0)), 0.35)
colors = ListedColormap(["#f1eff3", fill])
hatch_color = "#51466c"

fig, axes = plt.subplots(
    2,
    3,
    figsize=(9, 7),
)

fig.subplots_adjust(
    left=0.07,
    right=0.98,
    top=0.92,
    bottom=0.13,
    wspace=0.18,
    hspace=0.40,
)

for ax, (name, (where, label)) in zip(axes.flat, selections.items(), strict=True):
    cartesian = set(bin_pairs(tomo, where=where))
    upper = set(bin_pairs(tomo, topology="upper", where=where))
    lower = set(bin_pairs(tomo, topology="lower", where=where))

    mask = np.array(
        [[(i, j) in cartesian for j in keys] for i in keys],
        dtype=int,
    )

    ax.imshow(
        mask,
        origin="upper",
        cmap=colors,
        vmin=0,
        vmax=1,
    )

    for row, i in enumerate(keys):
        for col, j in enumerate(keys):
            hatch = ""

            if (i, j) in upper:
                hatch += "///"

            if (i, j) in lower:
                hatch += "\\\\\\"

            if hatch:
                ax.add_patch(
                    Rectangle(
                        (col - 0.5, row - 0.5),
                        1,
                        1,
                        facecolor="none",
                        edgecolor=hatch_color,
                        linewidth=0,
                        hatch=hatch,
                    )
                )

    ax.set_title(f"{name}\n${label}$", fontsize=12, pad=4)

    ax.set_xticks(range(n), keys)
    ax.set_yticks(range(n), keys)
    ax.tick_params(labelsize=9)

    ax.set_xlabel("$j$")
    ax.set_ylabel("$i$")

    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)

    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

handles = [
    Patch(
        facecolor=fill,
        label="Cartesian",
    ),
    Patch(
        facecolor=fill,
        edgecolor=hatch_color,
        hatch="///",
        label="Upper triangular",
    ),
    Patch(
        facecolor=fill,
        edgecolor=hatch_color,
        hatch="\\\\\\",
        label="Lower triangular",
    ),
    Patch(
        facecolor=fill,
        edgecolor=hatch_color,
        hatch="///\\\\\\",
        label="Shared diagonal",
    ),
]

fig.legend(
    handles=handles,
    loc="lower center",
    ncol=4,
    frameon=False,
    fontsize=10,
)

plt.show()
