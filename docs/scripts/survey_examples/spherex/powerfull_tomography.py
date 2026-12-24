import matplotlib.pyplot as plt
import numpy as np

from binny.style import get_colors
from binny.surveys import (
    build_survey_tomography,
    load_survey_config,
)

scenario = "powerfull26"

entries = [
    entry for entry in load_survey_config("spherex")["tomography"] if entry["scenario"] == scenario
]

fig, axes = plt.subplots(
    int(np.ceil(len(entries) / 2)),
    2,
    figsize=(12, 10),
    squeeze=False,
)

for ax, entry in zip(axes.flat, entries, strict=False):
    result = build_survey_tomography(
        "spherex",
        role="lens",
        scenario=scenario,
        sample=entry["sample"],
    )

    sigma0 = entry["uncertainties"]["scatter_scale"]
    colors = get_colors(result.n_bins)

    keys = list(result.bins)

    if result.n_bins > 50:
        keys = [i for i in keys if 0.8 <= result.z[np.argmax(result.bins[i])] <= 1.2]

    for i in keys:
        curve = result.bins[i]

        ax.fill_between(
            result.z,
            0.0,
            curve,
            color=colors[i],
            alpha=0.65,
            linewidth=0.0,
        )

        ax.plot(
            result.z,
            curve,
            color="k",
            linewidth=0.8 if len(keys) > 30 else 1.8,
        )

    ax.axhline(0.0, color="k", linewidth=2.0)

    if result.n_bins > 50:
        ax.set_xlim(0.75, 1.25)
        suffix = " (zoom)"
    else:
        ax.set_xlim(0.0, 4.6)
        suffix = ""

    ax.set_ylim(bottom=0.0)
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"Normalized $n_i(z)$")

    ax.set_title(
        rf"$\sigma_0={sigma0:g}$: "
        f"{result.n_bins} bins{suffix}"
    )

for ax in list(axes.flat)[len(entries) :]:
    ax.set_visible(False)

fig.suptitle(f"SPHEREx {scenario} tomography", fontsize=16)
fig.tight_layout()
plt.show()
