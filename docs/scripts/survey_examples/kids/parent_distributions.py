import matplotlib.pyplot as plt
import numpy as np

from binny.style import get_colors
from binny.surveys import build_survey_tomography
from binny.utils.normalization import normalize_1d

releases = {
    "450": "KiDS-450",
    "kv450": "KiDS+VIKING-450",
    "1000": "KiDS-1000",
    "1000_vdb22": "KiDS-1000 vdB22",
    "legacy": "KiDS-Legacy",
}


def load_sample(year, **kwargs):
    return build_survey_tomography(
        "kids",
        year=year,
        role="source",
        include_tomo_metadata=True,
        **kwargs,
    )


def plot_bins(ax, result, title, show_parent=False):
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

    if show_parent:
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

    ax.set_xlim(0.0, 3.5)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$n_i(z)$")
    ax.set_title(title)

    legend = ax.legend(
        loc="upper right",
        fontsize=9,
        frameon=True,
        framealpha=1.0,
        facecolor="white",
    )
    legend.set_zorder(10000)


fig, ax = plt.subplots(figsize=(9, 5))

colors = get_colors(len(releases))

for (year, label), color in zip(releases.items(), colors, strict=True):
    result = load_sample(year)
    parent = normalize_1d(result.z, result.nz)

    definition = "sum proxy" if year in {"450", "kv450"} else "NGAL-weighted proxy"

    ax.plot(
        result.z,
        parent,
        color=color,
        linewidth=2.0,
        label=f"{label} ({definition})",
    )

ax.axhline(0.0, color="k", linewidth=2.0)
ax.set_xlim(0.0, 3.5)
ax.set_xlabel(r"$z$")
ax.set_ylabel(r"$n(z)$")
ax.set_ylim(bottom=0.0)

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
