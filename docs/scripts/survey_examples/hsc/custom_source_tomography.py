import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import build_survey_tomography

years = {
    "y1": "HSC Y1",
    "y3": "HSC Y3",
}

schemes = {
    "equidistant": "Equidistant",
    "equal_number": "Equipopulated",
}

fig, axes = plt.subplots(
    len(years),
    len(schemes),
    figsize=(11.5, 8.5),
    sharex=True,
)

for row, (year, release) in enumerate(years.items()):
    original = build_survey_tomography(
        "hsc",
        year=year,
        role="source",
    )

    weights = {index: 1.0 for index in original.bins}

    for col, (scheme, label) in enumerate(schemes.items()):
        ax = axes[row, col]

        result = build_survey_tomography(
            "hsc",
            year=year,
            role="source",
            overrides={
                "kind": "deterministic",
                "parent_bin_weights": weights,
                "bins": {
                    "scheme": scheme,
                    "range": [0.025, 3.5],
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
        ax.set_xlim(0.0, 3.5)
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel(r"$z$")
        ax.set_ylabel(r"$n_i(z)$")
        ax.set_title(f"{release}: {label}")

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
