"""Animate banded tomographic bin selections."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap, to_hex
from matplotlib.patches import Patch, Rectangle

from binny.analysis import bin_pairs
from binny.style import cmap, pastelize
from binny.tomography import build_tomography

OUTFILE = (
    Path(__file__).resolve().parent.parent / "_static" / "animations" / "banded_selections.gif"
)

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

fill = pastelize(to_hex(cmap(0.0)), 0.35)
colors = ListedColormap(["#f1eff3", fill])
hatch_color = "#51466c"

names = {
    0: "Diagonal",
    1: "Tridiagonal",
    2: "Pentadiagonal",
    3: "Heptadiagonal",
    4: "Nonadiagonal",
}

fig = plt.figure(figsize=(7.5, 8.5), facecolor="white")

gs = fig.add_gridspec(
    5,
    1,
    height_ratios=[6.0, 0.65, 0.45, 0.55, 1.65],
    left=0.10,
    right=0.90,
    top=0.92,
    bottom=0.04,
    hspace=0.15,
)

ax = fig.add_subplot(gs[0])
ax_counts = fig.add_subplot(gs[2])
ax_legend = fig.add_subplot(gs[3])
ax_code = fig.add_subplot(gs[4])

for panel in (ax_counts, ax_legend, ax_code):
    panel.set_axis_off()

handles = [
    Patch(facecolor=fill, label="Cartesian"),
    Patch(
        facecolor=fill,
        edgecolor=hatch_color,
        hatch="///",
        label="Upper triangular",
    ),
    Patch(
        facecolor=fill,
        edgecolor=hatch_color,
        hatch="\\" * 3,
        label="Lower triangular",
    ),
]

ax_legend.legend(
    handles=handles,
    loc="center",
    ncol=3,
    frameon=False,
    fontsize=14,
)

counts = ax_counts.text(
    0.5,
    0.5,
    "",
    ha="center",
    va="center",
    fontsize=14,
    transform=ax_counts.transAxes,
)

ax_code.add_patch(
    Rectangle(
        (0.0, 0.0),
        1.0,
        1.0,
        transform=ax_code.transAxes,
        facecolor="#f5f3f7",
        edgecolor="#ded9e5",
        linewidth=0.8,
    )
)

code = ax_code.text(
    0.05,
    0.50,
    "",
    family="monospace",
    fontsize=13,
    va="center",
    ha="left",
    color="#34303d",
    linespacing=1.5,
    transform=ax_code.transAxes,
)

bandwidth = ax_code.text(
    0.95,
    0.84,
    "",
    fontsize=12,
    fontweight="bold",
    color=hatch_color,
    ha="right",
    va="center",
    transform=ax_code.transAxes,
)


def update(k):
    ax.clear()

    where = f"abs(indices[0] - indices[1]) <= {k}"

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
        interpolation="nearest",
    )

    for row, i in enumerate(keys):
        for col, j in enumerate(keys):
            hatch = ""

            if (i, j) in upper:
                hatch += "///"

            if (i, j) in lower:
                hatch += "\\" * 3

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

    name = names.get(k, "Banded")

    if k == n - 1:
        name = "Full matrix"

    ax.set_title(
        rf"{name} selection: $|i-j|\leq {k}$",
        fontsize=17,
        pad=12,
    )

    ax.set_xticks(range(n), keys)
    ax.set_yticks(range(n), keys)
    ax.tick_params(axis="both", labelsize=13)

    ax.set_xlabel("Bin $j$", fontsize=16, labelpad=5)
    ax.set_ylabel("Bin $i$", fontsize=16, labelpad=5)

    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)

    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    counts.set_text(f"Cartesian: {len(cartesian)}   |   Upper/lower: {len(upper)} each")

    bandwidth.set_text(f"k = {k}")

    code.set_text(f'pairs = bin_pairs(\n    tomo,\n    where="{where}",\n)')


frames = list(range(n)) + list(range(n - 2, 0, -1))

animation = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=1500,
    blit=False,
    repeat=True,
)

OUTFILE.parent.mkdir(parents=True, exist_ok=True)

animation.save(
    OUTFILE,
    writer=PillowWriter(fps=2 / 3),
    dpi=200,
)

plt.close(fig)

print(f"Saved animation to: {OUTFILE}")
