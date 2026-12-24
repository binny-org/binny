import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import build_survey_tomography

samples = [
    ("y1", "source", "HSC Y1 source"),
    ("y3", "source", "HSC Y3 source"),
    ("y3", "lens", "HSC Y3 SDSS-BOSS lens"),
]

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, (year, role, title) in zip(axes, samples, strict=True):
    result = build_survey_tomography(
        "hsc",
        year=year,
        role=role,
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

    ax.axhline(0.0, color="k", linewidth=2.0)
    ax.set_xlim((0.0, 3.5) if role == "source" else (0.1, 0.75))
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$n_i(z)$")
    ax.set_title(title)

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
