"""Visualize the official DESI DR1 redshift distributions."""

import matplotlib.pyplot as plt
import numpy as np

from binny.style import get_colors
from binny.surveys import build_survey_tomography, load_survey_config

entries = load_survey_config("desi")["tomography"]

tracers = list(dict.fromkeys(entry["sample_properties"]["tracer"] for entry in entries))

regions = ("NGC", "SGC")
colors = get_colors(len(tracers))

fig, axes = plt.subplots(
    len(tracers),
    len(regions),
    figsize=(11.5, 3.0 * len(tracers)),
    squeeze=False,
)

for i, (tracer, color) in enumerate(zip(tracers, colors, strict=True)):
    for j, region in enumerate(regions):
        ax = axes[i, j]

        entry = next(
            entry
            for entry in entries
            if entry["sample_properties"]["tracer"] == tracer
            and entry["sample_properties"]["region"] == region
        )

        result = build_survey_tomography(
            "desi",
            sample=entry["sample"],
        )

        z = result.z
        curve = np.asarray(result.nz, dtype=float)

        ax.fill_between(
            z,
            0.0,
            curve,
            color=color,
            alpha=0.65,
            linewidth=0.0,
            zorder=10,
        )

        ax.plot(
            z,
            curve,
            color="k",
            linewidth=1.8,
            zorder=20,
        )

        ax.plot(
            z,
            np.zeros_like(z),
            color="k",
            linewidth=2.0,
            zorder=1000,
        )

        z_min, z_max = entry["bins"]["edges"]
        padding = 0.05 * (z_max - z_min)

        ax.set_xlim(z_min - padding, z_max + padding)
        ax.set_ylim(bottom=0.0)
        ax.set_title(f"{tracer} — {region}")
        ax.set_xlabel("Redshift $z$")

        if j == 0:
            ax.set_ylabel(r"Normalized $n(z)$")

plt.suptitle("DESI DR1 redshift distributions", fontsize=16)
plt.tight_layout(rect=(0, 0, 1, 0.97))
