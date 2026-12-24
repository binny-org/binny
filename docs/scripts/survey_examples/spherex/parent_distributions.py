import matplotlib.pyplot as plt

from binny.style import get_colors
from binny.surveys import (
    build_survey_tomography,
    load_survey_config,
)

entries = load_survey_config("spherex")["tomography"]

samples = [entry["sample"] for entry in entries if entry["scenario"] == "v28"]

colors = get_colors(len(samples))

fig, axes = plt.subplots(
    2,
    1,
    figsize=(11, 10),
    sharex=True,
)

insets = [ax.inset_axes([0.49, 0.24, 0.47, 0.48]) for ax in axes]

for sample, color in zip(samples, colors, strict=True):
    for scenario, targets in [
        ("powerfull26", axes),
        ("v28", insets),
    ]:
        result = build_survey_tomography(
            "spherex",
            role="lens",
            scenario=scenario,
            sample=sample,
        )

        density = result.spec["sample_properties"]["number_density"]["n_gal_arcmin2"]

        sigma0 = result.spec["uncertainties"]["scatter_scale"]

        curves = [
            result.nz,
            density * result.nz,
        ]

        for ax, curve in zip(targets, curves, strict=True):
            ax.plot(
                result.z,
                curve,
                color=color,
                linestyle="-" if scenario == "powerfull26" else "--",
                linewidth=2.2 if scenario == "powerfull26" else 1.5,
                label=rf"$\sigma_0={sigma0:g}$",
            )

axes[0].set_ylabel(r"Normalized $n(z)$")
axes[1].set_ylabel(
    r"$\mathrm{d}N/(\mathrm{d}z\,\mathrm{d}\Omega)$"
    r" [arcmin$^{-2}$]"
)

axes[0].set_title("Normalized parent distributions")
axes[1].set_title("Absolute angular distributions")
axes[1].set_xlabel(r"$z$")

for ax in axes:
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(bottom=0.0)

    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        ncol=2,
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        fontsize=10,
    )

for ax in insets:
    ax.set_title("Native v28", fontsize=11)
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(bottom=0.0)
    ax.set_xticks([0, 1, 2, 3])
    ax.tick_params(labelsize=9)
    ax.set_xlabel(r"$z$", fontsize=10)

fig.tight_layout(h_pad=1.5)
plt.show()
