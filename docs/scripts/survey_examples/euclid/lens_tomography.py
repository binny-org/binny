import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import build_survey_tomography


def plot_bins(ax, result, title, show_parent=False):
    colors = get_colors(result.n_bins)

    for (_, curve), color in zip(result.bins.items(), colors, strict=True):
        ax.fill_between(
            result.z,
            0.0,
            curve,
            color=color,
            alpha=0.65,
            linewidth=0.0,
            zorder=10,
        )

        ax.plot(
            result.z,
            curve,
            color="k",
            linewidth=1.8,
            zorder=20,
        )

    if show_parent:
        ax.plot(
            result.z,
            result.nz,
            color="k",
            linestyle="--",
            linewidth=1.5,
            label="Parent distribution",
            zorder=30,
        )

        ax.legend(
            frameon=True,
            fontsize=9,
            loc="upper right",
        )

    ax.axhline(
        0.0,
        color="k",
        linewidth=2.0,
        zorder=1000,
    )

    ax.set_title(f"{title}: {result.n_bins} bins")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylim(bottom=0.0)


years = ["nominal", "dr3_like"]
titles = ["Spectroscopic lenses", "Photometric lenses"]

fig, axes = plt.subplots(
    1,
    len(years),
    figsize=(11.5, 4.8),
)

for ax, year, title in zip(axes, years, titles, strict=True):
    result = build_survey_tomography(
        "euclid",
        year=year,
        role="lens",
    )

    plot_bins(ax, result, title)

axes[0].set_xlim(0.75, 1.9)
axes[1].set_xlim(0.0, 3.0)
axes[0].set_ylabel(r"Normalized $n_i(z)$")

plt.tight_layout()
