"""Animate parent redshift distribution statistics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle

from binny.analysis import parent_stats
from binny.nz import nz_model
from binny.style import cmap, pastelize

OUTFILE = (
    Path(__file__).resolve().parent.parent / "_static" / "animations" / "parent_statistics.gif"
)

z = np.linspace(0.0, 2.0, 1000)
nz = nz_model(
    "smail",
    z,
    z0=0.2,
    alpha=2.0,
    beta=1.0,
    normalize=True,
)

stats = parent_stats(z, nz, decimal_places=None)
moments = stats["moments"]
quantiles = stats["quantiles"]

color = to_hex(cmap(0.0))
highlight = to_hex(cmap(0.8))
fill = pastelize(color, 0.35)

frames = [
    ("Mean", "mean"),
    ("Median", "median"),
    ("Mode", "mode"),
    ("Standard deviation", "std"),
    ("16th percentile", 0.16),
    ("50th percentile", 0.50),
    ("84th percentile", 0.84),
    ("Central 68% interval", "width_68"),
    ("Peak height", "mode_height"),
]

fig = plt.figure(figsize=(6.0, 7.0), facecolor="white")
gs = fig.add_gridspec(
    4,
    1,
    height_ratios=[5.0, 0.65, 0.5, 2.5],
    left=0.13,
    right=0.95,
    top=0.87,
    bottom=0.05,
    hspace=0.15,
)

ax = fig.add_subplot(gs[0])
ax_result = fig.add_subplot(gs[2])
ax_code = fig.add_subplot(gs[3])

ax_result.set_axis_off()
ax_code.set_axis_off()

result = ax_result.text(
    0.5,
    0.5,
    "",
    ha="center",
    va="center",
    fontsize=14,
    transform=ax_result.transAxes,
)

ax_code.add_patch(
    Rectangle(
        (0.0, 0.0),
        1.0,
        1.0,
        transform=ax_code.transAxes,
        facecolor="#f5f3f7",
        edgecolor="#ded9e5",
        linewidth=0.8,
    )
)

code = ax_code.text(
    0.05,
    0.5,
    "",
    family="monospace",
    fontsize=13,
    va="center",
    linespacing=1.5,
    transform=ax_code.transAxes,
)


def shade(lo, hi):
    ax.fill_between(
        z,
        nz,
        where=(z >= lo) & (z <= hi),
        color=fill,
        alpha=0.9,
    )


def marker(value):
    ax.axvline(
        value,
        color=highlight,
        linestyle="--",
        linewidth=2,
    )


def update(frame):
    title, key = frame
    ax.clear()

    ax.fill_between(z, nz, color=color, alpha=0.08)
    ax.plot(z, nz, color=color, linewidth=2)

    if isinstance(key, float):
        value = quantiles[key]
        shade(0, value)
        marker(value)
        expression = f'stats["quantiles"][{key:.2f}]'

    elif key == "std":
        value = moments[key]
        mean = moments["mean"]
        shade(mean - value, mean + value)
        marker(mean - value)
        marker(mean + value)
        expression = 'stats["moments"]["std"]'

    elif key == "width_68":
        value = moments[key]
        lo = quantiles[0.16]
        hi = quantiles[0.84]
        shade(lo, hi)
        marker(lo)
        marker(hi)
        expression = 'stats["moments"]["width_68"]'

    elif key == "mode_height":
        value = stats["peaks"][key]
        mode = moments["mode"]
        ax.vlines(mode, 0, value, color=highlight, linewidth=2)
        ax.scatter(mode, value, color=highlight, s=65, zorder=5)
        expression = 'stats["peaks"]["mode_height"]'

    else:
        value = moments[key]
        marker(value)
        expression = f'stats["moments"]["{key}"]'

    ax.set_title(
        f"Smail parent distribution\n{title}",
        fontsize=16,
        pad=12,
    )
    ax.set_xlabel("Redshift $z$", fontsize=16)
    ax.set_ylabel("$n(z)$", fontsize=16)
    ax.set_xlim(z.min(), z.max())
    ax.set_ylim(0, 1.15 * nz.max())
    ax.tick_params(labelsize=13)

    result.set_text(f"{title}: {value:.4f}")
    code.set_text(
        'nz = nz_model("smail", z, z0=0.2,\n'
        "              alpha=2, beta=1,\n"
        "              normalize=True)\n"
        "stats = parent_stats(z, nz)\n"
        f"{expression}"
    )


animation = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=2000,
    blit=False,
    repeat=True,
)

OUTFILE.parent.mkdir(parents=True, exist_ok=True)
animation.save(OUTFILE, writer=PillowWriter(fps=0.5), dpi=300)
plt.close(fig)

print(f"Saved animation to: {OUTFILE}")
