import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import build_survey_tomography
from binny.utils.normalization import normalize_1d

samples = [
    ("y1", "source", "HSC Y1 (sum proxy)"),
    ("y3", "source", "HSC Y3 (sum proxy)"),
    ("y3", "lens", "HSC Y3 BOSS (count-weighted)"),
]

fig, ax = plt.subplots(figsize=(9, 5))

colors = get_colors(len(samples))

for (year, role, label), color in zip(samples, colors, strict=True):
    result = build_survey_tomography(
        "hsc",
        year=year,
        role=role,
    )

    parent = normalize_1d(result.z, result.nz)

    ax.plot(
        result.z,
        parent,
        color=color,
        linewidth=2.0,
        label=label,
    )

ax.axhline(0.0, color="k", linewidth=2.0)
ax.set_xlim(0.0, 3.5)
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
