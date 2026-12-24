import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import build_survey_tomography

samples = {
    "crs_bg": "Bright galaxies",
    "crs_lrg": "Luminous red galaxies",
}

fig, ax = plt.subplots(figsize=(9, 5))

colors = get_colors(len(samples))

for (sample, label), color in zip(samples.items(), colors, strict=True):
    result = build_survey_tomography(
        "4most",
        role="lens",
        scenario="target",
        sample=sample,
    )

    ax.plot(
        result.z,
        result.nz,
        color=color,
        linewidth=2.0,
        label=label,
    )

ax.axhline(0.0, color="k", linewidth=2.0)
ax.set_xlim(0.0, 1.1)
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
