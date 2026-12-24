import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from binny.axes import (
    equal_number_edges,
    equidistant_chi_edges,
)
from binny.style import get_colors
from binny.surveys import build_survey_tomography

sample = "lrg_sgc"

parent = build_survey_tomography(
    "desi",
    sample=sample,
)

z_min, z_max = parent.spec["bins"]["edges"]

cosmo = ccl.CosmologyVanillaLCDM()

z_fine = np.linspace(z_min, z_max, 10000)
nz_fine = np.interp(z_fine, parent.z, parent.nz)

a = 1.0 / (1.0 + z_fine)
chi = ccl.comoving_radial_distance(cosmo, a)

dz_dchi = np.gradient(z_fine, chi)
nz_chi = nz_fine * dz_dchi

equal_chi_edges = equidistant_chi_edges(
    z_fine,
    chi,
    n_bins=3,
)

population_chi_edges = equal_number_edges(
    chi,
    nz_chi,
    n_bins=3,
)

population_z_edges = np.interp(
    population_chi_edges,
    chi,
    z_fine,
)

examples = [
    (r"Equidistant in $z$", {"scheme": "equidistant", "n_bins": 3}),
    (r"Equipopulated in $z$", {"scheme": "equipopulated", "n_bins": 3}),
    (r"Equidistant in $z$", {"scheme": "equidistant", "n_bins": 4}),
    (r"Equipopulated in $z$", {"scheme": "equipopulated", "n_bins": 6}),
    (r"Equidistant in $\chi$", {"edges": equal_chi_edges.tolist()}),
    (r"Equipopulated in $\chi$", {"edges": population_z_edges.tolist()}),
]

fig, axes = plt.subplots(
    3,
    2,
    figsize=(11.5, 12.0),
    sharex=True,
    sharey=True,
)

for ax, (title, bins) in zip(axes.flat, examples, strict=True):
    if "scheme" in bins:
        bins = {**bins, "range": [z_min, z_max]}

    result = build_survey_tomography(
        "desi",
        sample=sample,
        overrides={
            "bins": bins,
            "normalize_bins": False,
        },
    )

    n_bins = result.n_bins

    colors = get_colors(result.n_bins)

    for (i, curve), color in zip(result.bins.items(), colors, strict=True):
        ax.fill_between(
            result.z,
            0.0,
            curve,
            color=color,
            alpha=0.65,
            linewidth=0.0,
            label=f"Bin {i + 1}",
            zorder=10,
        )

        ax.plot(
            result.z,
            curve,
            color="k",
            linewidth=1.8,
            zorder=20,
        )

    ax.plot(
        parent.z,
        parent.nz,
        color="k",
        linestyle="--",
        linewidth=1.5,
        label="Parent distribution",
        zorder=30,
    )

    ax.plot(
        parent.z,
        np.zeros_like(parent.z),
        color="k",
        linewidth=2.0,
        zorder=1000,
    )

    padding = 0.05 * (z_max - z_min)

    ax.set_xlim(z_min - padding, z_max + padding)
    ax.set_ylim(bottom=0.0)
    ax.set_title(f"{title}: {n_bins} bins")
    legend = ax.legend(
        frameon=True, fontsize=9, loc="upper left", framealpha=1.0, facecolor="white"
    )
    legend.set_zorder(10000)

for ax in axes[-1]:
    ax.set_xlabel("Redshift $z$")

for ax in axes[:, 0]:
    ax.set_ylabel(r"$n_i(z)$")

fig.suptitle(
    "DESI DR1 LRG SGC: spectroscopic tomography",
    fontsize=16,
)

plt.tight_layout()
