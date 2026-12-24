import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import build_survey_tomography
from binny.utils.normalization import normalize_1d

years = ("y1", "y3", "y6")
roles = ("lens", "source")
colors = get_colors(len(years))

fig, axes = plt.subplots(
    1,
    len(roles),
    figsize=(11.5, 4.5),
)

for ax, role in zip(axes, roles, strict=True):
    for year, color in zip(years, colors, strict=True):
        result = build_survey_tomography(
            "des",
            year=year,
            role=role,
        )

        nz = normalize_1d(result.z, result.nz)
        sample = result.spec["sample_properties"]["sample"]

        label = f"{year.upper()} {sample}"

        if year == "y6" and role == "source":
            label += " (sum proxy)"

        ax.plot(
            result.z,
            nz,
            color=color,
            linewidth=2.0,
            linestyle="--" if year == "y6" and role == "source" else "-",
            label=label,
            zorder=20,
        )

    ax.axhline(0.0, color="k", linewidth=2.0, zorder=1000)
    ax.set_title(f"{role.capitalize()} populations")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"Normalized $n(z)$")
    ax.set_xlim(left=0.0)

    legend = ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        fontsize=9,
    )
    legend.set_zorder(10000)

plt.tight_layout()
