import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import (
    build_survey_tomography,
    load_survey_config,
)

entries = load_survey_config("4most")["tomography"]

samples = [
    entry
    for entry in entries
    if entry["scenario"] == "target" and entry["sample"].startswith("crs_bg_r")
]

fig, ax = plt.subplots(figsize=(9, 5))

colors = get_colors(len(samples))

for entry, color in zip(samples, colors, strict=True):
    result = build_survey_tomography(
        "4most",
        role="lens",
        scenario="target",
        sample=entry["sample"],
    )

    selection = entry["sample_properties"]["selection"]
    lower, upper = selection["magnitude_range"]

    ax.plot(
        result.z,
        result.nz,
        color=color,
        linewidth=2.0,
        label=rf"${lower:g} < r < {upper:g}$",
    )

parent = build_survey_tomography(
    "4most",
    role="lens",
    scenario="target",
    sample="crs_bg",
)

ax.plot(
    parent.z,
    parent.nz,
    color="k",
    linestyle="--",
    linewidth=1.8,
    label="Combined BG",
    zorder=30,
)

ax.axhline(0.0, color="k", linewidth=2.0)
ax.set_xlim(0.0, 0.65)
ax.set_ylim(bottom=0.0)
ax.set_xlabel(r"$z$")
ax.set_ylabel(r"$n(z)$")

legend = ax.legend(
    loc="upper right",
    frameon=True,
    framealpha=1.0,
    facecolor="white",
)
legend.set_zorder(10000)

fig.tight_layout()
plt.show()
