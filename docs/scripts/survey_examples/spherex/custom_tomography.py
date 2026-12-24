import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from binny.axes import (
    equal_number_edges,
    equidistant_chi_edges,
)
from binny.style import get_colors
from binny.surveys import (
    build_survey_tomography,
    load_survey_config,
)

cfg = load_survey_config("spherex")

cosmo = ccl.Cosmology(**cfg["survey_meta"]["analysis"]["powerfull26"]["cosmology"])

sample = "sample_3"
scenario = "powerfull26"
n_bins = 5
limits = (0.05, 4.6)

parent = build_survey_tomography(
    "spherex",
    role="lens",
    scenario=scenario,
    sample=sample,
)

z = np.linspace(*limits, 10000)
nz = np.interp(z, parent.z, parent.nz)

chi = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z))

nz_chi = nz * np.gradient(z, chi)

distance_edges = equidistant_chi_edges(z, chi, n_bins=n_bins)

population_edges = equal_number_edges(chi, nz_chi, n_bins=n_bins)

examples = [
    (
        r"Equidistant in $z$",
        {
            "scheme": "equidistant",
            "range": list(limits),
            "n_bins": n_bins,
        },
    ),
    (
        r"Equipopulated in $z$",
        {
            "scheme": "equal_number",
            "range": list(limits),
            "n_bins": n_bins,
        },
    ),
    (
        r"Equidistant in $\chi$",
        {"edges": distance_edges.tolist()},
    ),
    (
        r"Equipopulated in $\chi$",
        {"edges": np.interp(population_edges, chi, z).tolist()},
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
        "spherex",
        role="lens",
        scenario=scenario,
        sample=sample,
        overrides={
            "kind": "deterministic",
            "uncertainties": None,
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
        )

        ax.plot(
            result.z,
            curve,
            color="k",
            linewidth=1.8,
        )

    ax.plot(
        result.z,
        result.nz,
        color="k",
        linestyle="--",
        linewidth=1.5,
        label=r"$n(z)$",
    )

    ax.axhline(0.0, color="k", linewidth=2.0)
    ax.set_xlim(0.0, 4.6)
    ax.set_ylim(bottom=0.0)
    ax.set_title(title)

    ax.legend(
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        fontsize=9,
    )

for ax in axes[-1]:
    ax.set_xlabel(r"$z$")

for ax in axes[:, 0]:
    ax.set_ylabel(r"$n_i(z)$")

fig.suptitle("SPHEREx custom tomography", fontsize=16)
fig.tight_layout()
plt.show()
