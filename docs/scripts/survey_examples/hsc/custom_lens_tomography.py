import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import build_survey_tomography

schemes = {
    "equidistant": "Equidistant",
    "equal_number": "Equipopulated",
}

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

for ax, (scheme, label) in zip(axes, schemes.items(), strict=True):
    result = build_survey_tomography(
        "hsc",
        year="y3",
        role="lens",
        overrides={
            "kind": "deterministic",
            "bins": {
                "scheme": scheme,
                "range": [0.11, 0.74],
                "n_bins": 6,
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
    ax.set_xlim(0.1, 0.75)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$n_i(z)$")
    ax.set_title(label)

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
