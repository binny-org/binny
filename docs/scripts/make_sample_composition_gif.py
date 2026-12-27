"""Animate parent redshift distribution composition."""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from binny.analysis import combine_parent_nz
from binny.style import cmap
from binny.surveys import build_survey_tomography

OUTFILE = (
    Path(__file__).resolve().parent.parent / "_static" / "animations" / "sample_composition.gif"
)

presets = {
    "BGS": "bgs_any_ngc",
    "LRG": "lrg_ngc",
    "ELG": "elg_ngc",
    "QSO": "qso_ngc",
}

samples = {
    name: build_survey_tomography(
        survey="desi",
        role="lens",
        sample=preset,
    )
    for name, preset in presets.items()
}

parents = {name: {"z": sample.z, "nz": sample.nz} for name, sample in samples.items()}

first_color = cmap(0.0)
second_color = cmap(0.65)
combined_color = "black"


z = np.linspace(
    min(sample.z.min() for sample in samples.values()),
    max(sample.z.max() for sample in samples.values()),
    2000,
)

frames = []

for first, second in combinations(samples, 2):
    z_combined, nz_combined = combine_parent_nz(
        [parents[first], parents[second]],
        z_target=z,
        interpolate=True,
    )

    snippet = "\n".join(
        [
            "z, nz = combine_parent_nz(",
            f'    [parents["{first}"], parents["{second}"]],',
            "    z_target=z, interpolate=True)",
        ]
    )

    frames.append((first, second, z_combined, nz_combined, snippet))

assert all(len(frame[-1].splitlines()) == 3 for frame in frames)

fig = plt.figure(figsize=(6.0, 7.0), facecolor="white")

gs = fig.add_gridspec(
    6,
    1,
    height_ratios=[2.0, 0.3, 2.0, 0.3, 2.0, 1.3],
    left=0.16,
    right=0.92,
    top=0.91,
    bottom=0.15,
    hspace=0.25,
)

ax_first = fig.add_subplot(gs[0])
ax_plus = fig.add_subplot(gs[1])
ax_second = fig.add_subplot(gs[2])
ax_equals = fig.add_subplot(gs[3])
ax_combined = fig.add_subplot(gs[4])
ax_code = fig.add_subplot(gs[5])
for ax in (ax_first, ax_second, ax_combined):
    position = ax.get_position()
    ax.set_position(
        [
            position.x0 + 0.1 * position.width,
            position.y0,
            0.8 * position.width,
            position.height,
        ]
    )

ax_code.set_position([0.16, 0.045, 0.76, 0.115])


for panel, symbol in ((ax_plus, "+"), (ax_equals, "=")):
    panel.set_axis_off()
    panel.text(
        0.5,
        0.5,
        symbol,
        fontsize=22,
        ha="center",
        va="center",
        transform=panel.transAxes,
    )

fig.suptitle(
    "DESI parent sample composition",
    x=0.54,
    fontsize=16,
    y=0.975,
)

ax_code.set_axis_off()

ax_code.add_patch(
    Rectangle(
        (0, 0),
        1,
        1,
        transform=ax_code.transAxes,
        facecolor="#f5f3f7",
        edgecolor="#ded9e5",
        linewidth=0.8,
    )
)

code = ax_code.text(
    0.04,
    0.5,
    "",
    family="monospace",
    fontsize=11,
    color="#34303d",
    va="center",
    linespacing=1.5,
    transform=ax_code.transAxes,
)

ymax = 1.15 * max(
    max(np.max(sample.nz) for sample in samples.values()),
    max(np.max(frame[3]) for frame in frames),
)


def draw_parent(ax, grid, curve, color, title, xlabel=False):
    ax.clear()

    ax.fill_between(
        grid,
        curve,
        color=color,
        alpha=0.45,
        linewidth=0,
    )

    ax.set_xlim(z.min(), z.max())
    ax.set_ylim(0, ymax)
    ax.set_ylabel("$n(z)$", fontsize=12)
    ax.tick_params(labelsize=10)

    ax.text(
        0.97,
        0.90,
        title,
        ha="right",
        va="top",
        fontsize=12,
        transform=ax.transAxes,
    )

    if xlabel:
        ax.set_xlabel("Redshift $z$", fontsize=12)
    else:
        ax.tick_params(labelbottom=False)


def update(index):
    first, second, z_combined, nz_combined, snippet = frames[index]

    draw_parent(
        ax_first,
        samples[first].z,
        samples[first].nz,
        first_color,
        first,
    )

    draw_parent(
        ax_second,
        samples[second].z,
        samples[second].nz,
        second_color,
        second,
    )

    ax_combined.clear()

    for name, color in (
        (first, first_color),
        (second, second_color),
    ):
        sample = samples[name]

        ax_combined.fill_between(
            sample.z,
            sample.nz,
            color=color,
            alpha=0.45,
            linewidth=0,
        )

    ax_combined.plot(
        z_combined,
        nz_combined,
        color=combined_color,
        linewidth=1.2,
        zorder=10,
    )

    ax_combined.set_xlim(z.min(), z.max())
    ax_combined.set_ylim(0, ymax)
    ax_combined.set_ylabel("$n(z)$", fontsize=12)
    ax_combined.set_xlabel("Redshift $z$", fontsize=12)
    ax_combined.tick_params(labelsize=10)

    ax_combined.text(
        0.97,
        0.90,
        f"{first} + {second}",
        ha="right",
        va="top",
        fontsize=12,
        transform=ax_combined.transAxes,
    )

    code.set_text(snippet)


animation = FuncAnimation(
    fig,
    update,
    frames=range(len(frames)),
    interval=2500,
    blit=False,
    repeat=True,
)

OUTFILE.parent.mkdir(parents=True, exist_ok=True)

animation.save(
    OUTFILE,
    writer=PillowWriter(fps=0.4),
    dpi=300,
)

plt.close(fig)
print(f"Saved animation to: {OUTFILE}")
