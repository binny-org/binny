"""Animate tomographic bin diagnostics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from binny.analysis import bin_overlap, leakage_matrix, pearson_matrix
from binny.nz import nz_model
from binny.style import cmap
from binny.tomography import build_tomography_from_spec

OUTFILE = Path(__file__).resolve().parent.parent / "_static" / "animations" / "bin_diagnostics.gif"

z = np.linspace(0.0, 2.0, 1000)

nz = nz_model(
    "smail",
    z,
    z0=0.2,
    alpha=2.0,
    beta=1.0,
    normalize=True,
)

tomo = build_tomography_from_spec(
    z=z,
    nz=nz,
    tomo_spec={
        "kind": "photoz",
        "bins": {
            "edges": np.linspace(0.2, 1.2, 5).tolist(),
        },
        "uncertainties": {
            "scatter_scale": 0.065,
            "mean_offset": 0.01,
            "outlier_frac": 0.08,
            "outlier_scatter_scale": 0.20,
            "outlier_mean_offset": 0.25,
        },
        "normalize_bins": True,
    },
    include_tomo_metadata=True,
)

keys = list(tomo.bins)
n = len(keys)
edges = tomo.metadata["bins"]["bin_edges"]
colors = cmap(np.linspace(0, 1, n))

# Soften the Binny colormap for the diagnostic matrices.
matrix_colors = cmap(np.linspace(0, 1, 256))
matrix_colors[:, :3] = 0.60 * matrix_colors[:, :3] + 0.40
matrix_cmap = ListedColormap(matrix_colors)


def as_matrix(values):
    return np.array([[values[i][j] for j in keys] for i in keys])


overlap = as_matrix(
    bin_overlap(
        tomo.z,
        tomo.bins,
        method="min",
        unit="percent",
        normalize=True,
        decimal_places=None,
    )
)

cosine = as_matrix(
    bin_overlap(
        tomo.z,
        tomo.bins,
        method="cosine",
        unit="percent",
        normalize=False,
        decimal_places=None,
    )
)

leakage = as_matrix(
    leakage_matrix(
        tomo.z,
        tomo.bins,
        bin_edges=edges,
        unit="percent",
        decimal_places=None,
    )
)

pearson = as_matrix(
    pearson_matrix(
        tomo.z,
        tomo.bins,
        normalize=True,
        decimal_places=None,
    )
)

frames = [
    (
        "Distribution overlap (%)",
        overlap,
        'bin_overlap(\n    z, tomo.bins,\n    method="min", unit="percent")',
        "all",
    ),
    (
        "Cosine similarity (%)",
        cosine,
        'bin_overlap(\n    z, tomo.bins, method="cosine",\n    unit="percent", normalize=False)',
        "all",
    ),
    (
        "Redshift leakage (%)",
        leakage,
        'leakage_matrix(\n    z, tomo.bins, bin_edges=edges,\n    unit="percent")',
        "all",
    ),
    (
        "Inter-bin leakage (%)",
        leakage,
        "matrix = as_matrix(leakage_matrix(\n"
        "    z, tomo.bins, bin_edges=edges))\n"
        "matrix[~np.eye(n, dtype=bool)]",
        "off_diagonal",
    ),
    (
        "Pearson correlation",
        pearson,
        "pearson_matrix(\n    z, tomo.bins,\n    normalize=True)",
        "all",
    ),
]

assert all(len(frame[2].splitlines()) == 3 for frame in frames)


fig = plt.figure(figsize=(6.0, 7.0), facecolor="white")

gs = fig.add_gridspec(
    3,
    1,
    height_ratios=[2.4, 4.0, 1.8],
    left=0.14,
    right=0.94,
    top=0.94,
    bottom=0.04,
    hspace=0.75,
)

ax_nz = fig.add_subplot(gs[0])
position = ax_nz.get_position()
ax_nz.set_position(
    [
        position.x0 + 0.06,
        position.y0,
        position.width - 0.12,
        position.height,
    ]
)
ax_matrix = fig.add_subplot(gs[1])
ax_code = fig.add_subplot(gs[2])

position = ax_code.get_position()
ax_code.set_position(
    [
        position.x0,
        position.y0 + 0.035,
        position.width,
        position.height,
    ]
)

ax_code.set_axis_off()

ax_code.add_patch(
    Rectangle(
        (0, 0),
        1,
        1,
        transform=ax_code.transAxes,
        facecolor="#f5f3f7",
        edgecolor="#ded9e5",
        linewidth=0.8,
    )
)

code = ax_code.text(
    0.04,
    0.5,
    "",
    family="monospace",
    fontsize=11,
    color="#34303d",
    va="center",
    linespacing=1.4,
    transform=ax_code.transAxes,
)

ymax = 1.15 * max(np.max(curve) for curve in tomo.bins.values())


def update(frame):
    title, matrix, snippet, selection = frame

    ax_nz.clear()
    ax_matrix.clear()

    for i, key in enumerate(keys):
        curve = tomo.bins[key]

        ax_nz.plot(
            tomo.z,
            curve,
            color=colors[i],
            linewidth=1.8,
        )
        ax_nz.fill_between(
            tomo.z,
            curve,
            color=colors[i],
            alpha=0.15,
        )

    if matrix is leakage:
        for edge in edges:
            ax_nz.axvline(
                edge,
                color="gray",
                linestyle="--",
                linewidth=0.8,
                alpha=0.7,
            )

    ax_nz.set_title(
        "Photometric tomography",
        fontsize=15,
        pad=8,
    )
    ax_nz.set_xlabel(r"True redshift $z$", fontsize=12)
    ax_nz.set_ylabel(r"$n_i(z)$", fontsize=12)
    ax_nz.set_xlim(0, 2)
    ax_nz.set_ylim(0, ymax)
    ax_nz.tick_params(labelsize=10)

    is_pearson = matrix is pearson

    vmin = -1 if is_pearson else 0
    vmax = 1 if is_pearson else 100

    ax_matrix.imshow(
        matrix,
        cmap=matrix_cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    for i in range(n):
        for j in range(n):
            active = selection == "all" or (selection == "off_diagonal" and i != j)

            if not active:
                ax_matrix.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5),
                        1,
                        1,
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.85,
                    )
                )

            value = matrix[i, j]
            rgba = matrix_cmap((value - vmin) / (vmax - vmin))

            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]

            text_color = "white" if luminance < 0.5 else "black"

            if not active:
                text_color = "#aaaaaa"

            label = f"{value:.2f}" if is_pearson else f"{value:.1f}"

            ax_matrix.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=13,
                color=text_color,
                fontweight="normal",
            )

    ax_matrix.set_title(title, fontsize=15, pad=10)
    ax_matrix.set_xticks(range(n), range(1, n + 1))
    ax_matrix.set_yticks(range(n), range(1, n + 1))

    ax_matrix.set_xlabel(
        "True-redshift interval" if matrix is leakage else "Bin $j$",
        fontsize=12,
    )
    ax_matrix.set_ylabel("Bin $i$", fontsize=12)

    ax_matrix.set_xticks(
        np.arange(n + 1) - 0.5,
        minor=True,
    )
    ax_matrix.set_yticks(
        np.arange(n + 1) - 0.5,
        minor=True,
    )

    ax_matrix.grid(False)
    ax_matrix.grid(
        which="minor",
        color="white",
        linewidth=1.2,
    )
    ax_matrix.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )
    ax_matrix.tick_params(labelsize=11)

    code.set_text(snippet)


animation = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=2000,
    blit=False,
    repeat=True,
)

OUTFILE.parent.mkdir(parents=True, exist_ok=True)
animation.save(
    OUTFILE,
    writer=PillowWriter(fps=0.5),
    dpi=300,
)

plt.close(fig)
print(f"Saved animation to: {OUTFILE}")
