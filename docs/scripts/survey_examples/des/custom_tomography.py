import matplotlib.pyplot as plt
import numpy as np

from binny.style import get_colors
from binny.surveys import build_survey_tomography

examples = (
    ("Deterministic equidistant", "deterministic", "equidistant", {}),
    ("Deterministic equipopulated", "deterministic", "equipopulated", {}),
    (
        "Photometric equidistant",
        "photoz",
        "equidistant",
        {"scatter_scale": 0.05, "mean_offset": 0.0},
    ),
)

roles = ("lens", "source")

fig, axes = plt.subplots(
    len(examples),
    len(roles),
    figsize=(11.5, 12.0),
    sharex="col",
    sharey="col",
    squeeze=False,
)

for i, role in enumerate(roles):
    for j, (title, kind, scheme, uncertainties) in enumerate(examples):
        ax = axes[j, i]

        result = build_survey_tomography(
            "des",
            year="y3",
            role=role,
            overrides={
                "kind": kind,
                "bins": {
                    "scheme": scheme,
                    "n_bins": 5,
                },
                "uncertainties": uncertainties,
                "normalize_bins": False,
            },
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
            result.nz,
            color="k",
            linestyle="--",
            linewidth=1.5,
            label=r"$n(z)$",
            zorder=30,
        )

        ax.plot(
            result.z,
            np.zeros_like(result.z),
            color="k",
            linewidth=2.0,
            zorder=1000,
        )
        ax.set_title(f"{role.capitalize()}: {title}")
        if j == len(examples) - 1:
            ax.set_xlabel("Redshift $z$")
        z_min, z_max = result.z[0], result.z[-1]
        padding = 0.05 * (z_max - z_min)
        ax.set_xlim(z_min - padding, z_max + padding)
        ax.set_ylim(bottom=0.0)

        if i == 0:
            ax.set_ylabel(r"$n_i(z)$")

        legend = ax.legend(
            loc="upper right",
            frameon=True,
            framealpha=1.0,
            facecolor="white",
            fontsize=9,
        )
        legend.set_zorder(10000)

plt.tight_layout()
