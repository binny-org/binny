import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from binny.axes import (
    equal_number_edges,
    equidistant_chi_edges,
)
from binny.style import get_colors
from binny.surveys import build_survey_tomography

cosmo = ccl.CosmologyVanillaLCDM()

samples = [
    ("y1", "source", "HSC Y1 source", (0.025, 3.5)),
    ("y3", "source", "HSC Y3 source", (0.025, 3.5)),
    ("y3", "lens", "HSC Y3 SDSS-BOSS lens", (0.11, 0.74)),
]

n_bins = 5

for year, role, name, limits in samples:
    original = build_survey_tomography(
        "hsc",
        year=year,
        role=role,
    )

    overrides = {"kind": "deterministic"}

    if role == "source":
        weights = {i: 1.0 for i in original.bins}
        overrides["parent_bin_weights"] = weights

    z_min, z_max = limits

    parent = build_survey_tomography(
        "hsc",
        year=year,
        role=role,
        overrides={
            **overrides,
            "bins": {
                "scheme": "equidistant",
                "range": [z_min, z_max],
                "n_bins": n_bins,
            },
            "normalize_bins": False,
        },
    )

    z_fine = np.linspace(z_min, z_max, 10000)
    nz_fine = np.interp(z_fine, parent.z, parent.nz)

    a = 1.0 / (1.0 + z_fine)
    chi = ccl.comoving_radial_distance(cosmo, a)

    nz_chi = nz_fine * np.gradient(z_fine, chi)

    equal_chi_edges = equidistant_chi_edges(
        z_fine,
        chi,
        n_bins=n_bins,
    )

    population_chi_edges = equal_number_edges(
        chi,
        nz_chi,
        n_bins=n_bins,
    )

    population_z_edges = np.interp(
        population_chi_edges,
        chi,
        z_fine,
    )

    examples = [
        (
            r"Equidistant in $z$",
            {
                "scheme": "equidistant",
                "n_bins": n_bins,
                "range": [z_min, z_max],
            },
        ),
        (
            r"Equipopulated in $z$",
            {
                "scheme": "equal_number",
                "n_bins": n_bins,
                "range": [z_min, z_max],
            },
        ),
        (
            r"Equidistant in $\chi$",
            {"edges": equal_chi_edges.tolist()},
        ),
        (
            r"Equipopulated in $\chi$",
            {"edges": population_z_edges.tolist()},
        ),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.5, 8.5),
        sharex=True,
        sharey=True,
    )

    for ax, (title, bins) in zip(axes.flat, examples, strict=True):
        result = build_survey_tomography(
            "hsc",
            year=year,
            role=role,
            overrides={
                **overrides,
                "bins": bins,
                "normalize_bins": False,
            },
        )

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
            result.z,
            result.nz,
            color="k",
            linestyle="--",
            linewidth=1.5,
            label=r"$n(z)$",
            zorder=30,
        )

        ax.axhline(0.0, color="k", linewidth=2.0)

        padding = 0.05 * (z_max - z_min)
        ax.set_xlim(z_min - padding, z_max + padding)
        ax.set_ylim(bottom=0.0)
        ax.set_title(f"{title}: {result.n_bins} bins")

        legend = ax.legend(
            loc="upper right",
            frameon=True,
            framealpha=1.0,
            facecolor="white",
            fontsize=9,
        )
        legend.set_zorder(10000)

    for ax in axes[-1]:
        ax.set_xlabel(r"$z$")

    for ax in axes[:, 0]:
        ax.set_ylabel(r"$n_i(z)$")

    fig.suptitle(name, fontsize=16)
    fig.tight_layout()
    plt.show()
