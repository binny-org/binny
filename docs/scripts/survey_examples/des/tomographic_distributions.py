import matplotlib.pyplot as plt
import numpy as np

from binny.style import get_colors
from binny.surveys import build_survey_tomography

years = ("y1", "y3", "y6")
roles = ("lens", "source")

fig, axes = plt.subplots(
    len(years),
    len(roles),
    figsize=(11.5, 10.5),
    squeeze=False,
)

for i, year in enumerate(years):
    for j, role in enumerate(roles):
        ax = axes[i, j]

        result = build_survey_tomography(
            "des",
            year=year,
            role=role,
        )

        colors = get_colors(result.n_bins)

        for (index, curve), color in zip(result.bins.items(), colors, strict=True):
            ax.fill_between(
                result.z,
                0.0,
                curve,
                color=color,
                alpha=0.65,
                linewidth=0.0,
                label=f"Bin {index + 1}",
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
            result.z,
            np.zeros_like(result.z),
            color="k",
            linewidth=2.0,
            zorder=1000,
        )

        sample = result.spec["sample_properties"]["sample"]

        ax.set_title(f"DES {year.upper()} {sample}")
        ax.set_xlabel("Redshift $z$")
        z_min, z_max = result.z[0], result.z[-1]
        padding = 0.05 * (z_max - z_min)
        ax.set_xlim(z_min - padding, z_max + padding)

        if j == 0:
            ax.set_ylabel(r"Normalized $n_i(z)$")

        legend = ax.legend(
            frameon=True,
            fontsize=9,
            loc="upper right",
            framealpha=1.0,
            facecolor="white",
        )
        legend.set_zorder(10000)

fig.suptitle(
    "DES released tomographic redshift distributions",
    fontsize=16,
)

plt.tight_layout()
