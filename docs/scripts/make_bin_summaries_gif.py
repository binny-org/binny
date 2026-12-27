"""Animate tomographic bin summaries."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from binny.analysis import population_stats, shape_stats
from binny.nz import nz_model
from binny.style import cmap
from binny.tomography import build_tomography_from_spec

OUTFILE = Path(__file__).resolve().parent.parent / "_static" / "animations" / "bin_summaries.gif"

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
            "scheme": "equipopulated",
            "n_bins": 4,
        },
        "uncertainties": {
            "scatter_scale": [0.010, 0.012, 0.015, 0.018],
            "mean_offset": 0.0,
            "outlier_frac": [0.02, 0.05, 0.15, 0.26],
            "outlier_scatter_scale": [0.008, 0.010, 0.012, 0.015],
            "outlier_mean_offset": [0.35, 0.40, 0.45, 0.50],
        },
        "normalize_bins": True,
    },
    include_tomo_metadata=True,
)

shape = shape_stats(
    tomo.z,
    tomo.bins,
    center_method="median",
    decimal_places=None,
)

population = population_stats(
    tomo.bins,
    tomo.metadata,
    angular_density_total=30.0,
    fraction_mode="parent",
    decimal_places=None,
)

keys = list(tomo.bins)
colors = dict(zip(keys, cmap(np.linspace(0, 1, len(keys))), strict=True))

frames = [
    "Bin centers",
    "Distribution widths",
    "Population fractions",
    "Number densities",
    "Tail asymmetry",
]

fig = plt.figure(figsize=(6.0, 7.0), facecolor="white")

gs = fig.add_gridspec(
    4,
    1,
    height_ratios=[5.0, 0.65, 0.65, 2.5],
    left=0.13,
    right=0.95,
    top=0.87,
    bottom=0.05,
    hspace=0.15,
)

ax = fig.add_subplot(gs[0])
ax_result = fig.add_subplot(gs[2])
ax_code = fig.add_subplot(gs[3])

ax_result.set_axis_off()
ax_code.set_axis_off()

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
    0.5,
    "",
    family="monospace",
    fontsize=12,
    va="center",
    linespacing=1.5,
    color="#34303d",
    transform=ax_code.transAxes,
)

results = [
    ax_result.text(
        (i + 0.5) / len(keys),
        0.5,
        "",
        ha="center",
        va="center",
        fontsize=12,
        color=colors[key],
        transform=ax_result.transAxes,
    )
    for i, key in enumerate(keys)
]

ymax = 1.2 * max(np.max(curve) for curve in tomo.bins.values())


def update(frame):
    ax.clear()

    for i, key in enumerate(keys):
        curve = tomo.bins[key]
        color = colors[key]
        summary = shape["per_bin"][key]
        center = shape["centers"][key]
        quantiles = summary["quantiles"]

        ax.plot(
            tomo.z,
            curve,
            color=color,
            linewidth=2,
            label=f"Bin {i + 1}",
        )
        ax.fill_between(tomo.z, curve, color=color, alpha=0.08)

        if frame == "Bin centers":
            ax.axvline(
                center,
                color=color,
                linestyle="--",
                linewidth=1.8,
            )
            value = f"{center:.3f}"

        elif frame == "Distribution widths":
            lo = quantiles[0.16]
            hi = quantiles[0.84]

            ax.fill_between(
                tomo.z,
                curve,
                where=(tomo.z >= lo) & (tomo.z <= hi),
                color=color,
                alpha=0.45,
                interpolate=True,
            )

            value = f"{summary['moments']['width_68']:.3f}"

        elif frame == "Population fractions":
            ax.fill_between(tomo.z, curve, color=color, alpha=0.30)
            fraction = population["fractions"][key]
            value = f"{100 * fraction:.1f}%"

        elif frame == "Number densities":
            ax.fill_between(tomo.z, curve, color=color, alpha=0.30)
            density = 30.0 * population["fractions"][key]
            value = f"{density:.2f}"

        else:
            ax.fill_between(
                tomo.z,
                curve,
                where=tomo.z <= quantiles[0.16],
                color=color,
                alpha=0.20,
                interpolate=True,
            )
            ax.fill_between(
                tomo.z,
                curve,
                where=tomo.z >= quantiles[0.84],
                color=color,
                alpha=0.55,
                interpolate=True,
            )
            value = f"{summary['tail_asymmetry']:.3f}"

        results[i].set_text(f"Bin {i + 1}\n{value}")

    snippets = {
        "Bin centers": (
            'shape = shape_stats(z, tomo.bins,\n    center_method="median")\nshape["centers"]'
        ),
        "Distribution widths": (
            'shape = shape_stats(z, tomo.bins)\nshape["per_bin"][i]["moments"]\n     ["width_68"]'
        ),
        "Population fractions": (
            "pop = population_stats(\n"
            "    tomo.bins, tomo.metadata,\n"
            '    fraction_mode="parent")\n'
            'pop["fractions"]'
        ),
        "Number densities": (
            "pop = population_stats(\n"
            "    tomo.bins, tomo.metadata,\n"
            "    angular_density_total=30,\n"
            '    fraction_mode="parent")\n'
            '30 * pop["fractions"][i]'
        ),
        "Tail asymmetry": (
            'shape = shape_stats(z, tomo.bins)\nshape["per_bin"][i]["tail_asymmetry"]'
        ),
    }

    code.set_text(snippets[frame])

    title = frame
    if frame == "Number densities":
        title += r" [$\mathrm{arcmin}^{-2}$]"

    ax.set_title(
        f"Photometric tomography\n{title}",
        fontsize=16,
        pad=12,
    )

    ax.set_xlabel("Redshift $z$", fontsize=16)
    ax.set_ylabel("$n_i(z)$", fontsize=16)
    ax.set_xlim(z.min(), z.max())
    ax.set_ylim(0, ymax)
    ax.tick_params(labelsize=13)
    ax.legend(loc="upper right", fontsize=10, frameon=False)


animation = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=2000,
    blit=False,
    repeat=True,
)

OUTFILE.parent.mkdir(parents=True, exist_ok=True)
animation.save(OUTFILE, writer=PillowWriter(fps=0.5), dpi=300)
plt.close(fig)

print(f"Saved animation to: {OUTFILE}")
