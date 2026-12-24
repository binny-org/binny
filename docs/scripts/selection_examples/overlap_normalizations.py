import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from binny.style import cmap
from binny.utils.pairwise_metrics import overlap

z = np.linspace(0.0, 3.0, 601)

a = 2.0 * np.exp(-0.5 * ((z - 1.1) / 0.23) ** 2)
b = 0.7 * np.exp(-0.5 * ((z - 1.4) / 0.32) ** 2)

area_a = np.trapezoid(a, z)
area_b = np.trapezoid(b, z)

min_area = min(area_a, area_b)

purple = cmap(0.10)
blue = cmap(0.25)
neon = cmap(0.85)

panels = [
    ("Input distributions", None, a, b),
    ("PDF normalization", "pdf", a / area_a, b / area_b),
    ("Minimum-area normalization", "min_area", a / min_area, b / min_area),
    ("No normalization", "none", a, b),
]

fig, axes = plt.subplots(
    2,
    2,
    figsize=(10, 7.4),
    sharex=True,
    layout="constrained",
)

for ax, (title, normalization, x, y) in zip(axes.flat, panels, strict=True):
    ax.fill_between(
        z,
        0.0,
        x,
        color=purple,
        alpha=0.6,
        linewidth=0,
    )

    ax.fill_between(
        z,
        0.0,
        y,
        color=blue,
        alpha=0.6,
        linewidth=0,
    )

    if normalization is not None:
        ax.fill_between(
            z,
            0.0,
            np.minimum(x, y),
            color=neon,
            alpha=0.9,
            linewidth=0,
            zorder=5,
        )

        value = overlap(
            z,
            a,
            b,
            normalization=normalization,
        )

        title += f"\nOverlap = {value:.3f}"

        ax.legend(
            handles=[
                Patch(
                    facecolor=neon,
                    edgecolor="none",
                    alpha=0.9,
                    label="Overlap",
                ),
            ],
            loc="upper right",
            ncol=1,
            fontsize=10,
        )

    else:
        title += f"\nAreas: {area_a:.2f}, {area_b:.2f}"

    ax.plot(z, x, color="k", linewidth=1.8, zorder=10)
    ax.plot(z, y, color="k", linewidth=1.8, zorder=10)

    ax.axhline(0, color="k", linewidth=2.2)

    ax.set_title(title, fontsize=14)

    ax.set(
        xlim=(0.3, 2.3),
        ylim=(0, None),
    )

axes[0, 0].legend(
    handles=[
        Patch(
            facecolor=purple,
            edgecolor="k",
            label="Distribution 1",
        ),
        Patch(
            facecolor=blue,
            edgecolor="k",
            label="Distribution 2",
        ),
    ],
    loc="upper right",
    ncol=1,
    fontsize=10,
)

for ax in axes[:, 0]:
    ax.set_ylabel("Distribution amplitude")

for ax in axes[-1]:
    ax.set_xlabel("Redshift $z$")

plt.show()
