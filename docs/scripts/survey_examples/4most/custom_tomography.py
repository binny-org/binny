import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import build_survey_tomography

samples = [
    ("crs_bg", "BG", (0.1, 0.4)),
    ("crs_lrg", "LRG", (0.4, 1.0)),
]

schemes = {
    "equidistant": "Equidistant",
    "equal_number": "Equipopulated",
}

fig, axes = plt.subplots(
    len(samples),
    len(schemes),
    figsize=(11.5, 8.5),
    squeeze=False,
)

for row, (sample, name, limits) in enumerate(samples):
    for col, (scheme, label) in enumerate(schemes.items()):
        ax = axes[row, col]

        result = build_survey_tomography(
            "4most",
            role="lens",
            scenario="target",
            sample=sample,
            overrides={
                "kind": "deterministic",
                "bins": {
                    "scheme": scheme,
                    "range": list(limits),
                    "n_bins": 5,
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
            result.z,
            result.nz,
            color="k",
            linestyle="--",
            linewidth=1.5,
            label=r"$n(z)$",
            zorder=30,
        )

        ax.axhline(0.0, color="k", linewidth=2.0)

        z_min, z_max = limits
        padding = 0.05 * (z_max - z_min)

        ax.set_xlim(z_min - padding, z_max + padding)
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel(r"$z$")
        ax.set_ylabel(r"$n_i(z)$")
        ax.set_title(f"{name}: {label}")

        legend = ax.legend(
            loc="upper right",
            frameon=True,
            framealpha=1.0,
            facecolor="white",
            fontsize=9,
        )
        legend.set_zorder(10000)

fig.tight_layout()
plt.show()
