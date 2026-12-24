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


years = ["nominal", "dr1_like", "dr3_like"]

fig, axes = plt.subplots(
    len(years),
    1,
    figsize=(10.5, 10.5),
)

for ax, year in zip(axes, years, strict=True):
    result = build_survey_tomography(
        "euclid",
        year=year,
        role="source",
    )

    plot_bins(ax, result, f"Euclid {year}")
    ax.set_ylabel(r"Normalized $n_i(z)$")
    ax.set_xlim(0.0, result.z.max())

plt.tight_layout()
