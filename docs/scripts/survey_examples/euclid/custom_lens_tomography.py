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
schemes = ["equidistant", "equipopulated"]

fig, axes = plt.subplots(
    len(years),
    len(schemes),
    figsize=(11.5, 8.5),
)

for row, year in enumerate(years):
    parent = build_survey_tomography(
        "euclid",
        year=year,
        role="lens",
    )

    if year == "nominal":
        z_min, z_max = parent.spec["bins"]["edges"][0], parent.spec["bins"]["edges"][-1]
    else:
        z_min = float(parent.z.min())
        z_max = float(parent.z.max())

    for col, scheme in enumerate(schemes):
        overrides = {
            "bins": {
                "scheme": scheme,
                "n_bins": 4 if year == "nominal" else 5,
                "range": [z_min, z_max],
            },
            "normalize_bins": False,
        }

        if year == "dr3_like":
            overrides["kind"] = "deterministic"

        result = build_survey_tomography(
            "euclid",
            year=year,
            role="lens",
            overrides=overrides,
        )

        ax = axes[row, col]

        plot_bins(
            ax,
            result,
            f"{year}: {scheme.capitalize()}",
            show_parent=True,
        )

        ax.set_xlim(z_min, z_max)

for ax in axes[:, 0]:
    ax.set_ylabel(r"$n_i(z)$")

plt.tight_layout()
