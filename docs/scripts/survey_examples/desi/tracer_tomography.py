import matplotlib.pyplot as plt
import numpy as np

from binny.style import get_colors
from binny.surveys import build_survey_tomography

samples = {
    "bgs_any": 3,
    "bgs_bright": 3,
    "bgs_bright_21p5": 2,
    "elg": 4,
    "lrg": 4,
    "qso": 4,
}

fig, axes = plt.subplots(
    3,
    2,
    figsize=(11.5, 10.0),
)

for ax, (sample, n_bins) in zip(axes.flat, samples.items(), strict=True):
    parent = build_survey_tomography(
        "desi",
        sample=f"{sample}_ngc",
    )

    z_min, z_max = parent.spec["bins"]["edges"]

    result = build_survey_tomography(
        "desi",
        sample=f"{sample}_ngc",
        overrides={
            "bins": {
                "scheme": "equipopulated",
                "n_bins": n_bins,
                "range": [z_min, z_max],
            },
            "normalize_bins": False,
        },
    )

    colors = get_colors(result.n_bins)

    for (i, curve), color in zip(result.bins.items(), colors, strict=True):
        ax.fill_between(
            result.z,
            0.0,
            curve,
            color=color,
            alpha=0.65,
            linewidth=0.0,
            label=f"Bin {i + 1}",
            zorder=10,
        )

        ax.plot(
            result.z,
            curve,
            color="k",
            linewidth=1.8,
            zorder=20,
        )

    ax.plot(
        parent.z,
        parent.nz,
        color="k",
        linestyle="--",
        linewidth=1.5,
        zorder=30,
    )

    ax.plot(
        parent.z,
        np.zeros_like(parent.z),
        color="k",
        linewidth=2.0,
        zorder=1000,
    )

    padding = 0.05 * (z_max - z_min)

    tracer = parent.spec["sample_properties"]["tracer"]

    ax.set_xlim(z_min - padding, z_max + padding)
    ax.set_ylim(bottom=0.0)
    ax.set_title(f"{tracer}: {n_bins} equipopulated bins")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$n_i(z)$")
    legend = ax.legend(
        frameon=True, fontsize=9, loc="upper left", framealpha=1.0, facecolor="white"
    )
    legend.set_zorder(10000)

fig.suptitle(r"DESI DR1: equipopulated binning in $z$", fontsize=16)
plt.tight_layout()
