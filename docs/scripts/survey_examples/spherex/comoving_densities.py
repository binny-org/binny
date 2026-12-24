import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from binny.cosmology.ccl_wrappers import comoving_volume_weight
from binny.nz import comoving_density_distribution
from binny.style import get_colors
from binny.surveys import load_survey_config

entries = load_survey_config("spherex")["tomography"]

native = {entry["sample"]: entry for entry in entries if entry["scenario"] == "v28"}

smooth = {entry["sample"]: entry for entry in entries if entry["scenario"] == "powerfull26"}

colors = get_colors(len(native))
fig, ax = plt.subplots(figsize=(10, 5.5))

for (sample, entry), color in zip(native.items(), colors, strict=True):
    params = entry["nz"]["params"]
    sigma0 = entry["uncertainties"]["scatter_scale"]

    ax.stairs(
        params["density_input"],
        params["z_input"],
        color=color,
        linestyle="--",
        linewidth=1.5,
        baseline=None,
    )

    params = dict(smooth[sample]["nz"]["params"])
    params["normalize"] = False

    cosmo = ccl.Cosmology(**params["cosmology"])
    z = np.linspace(1e-4, 4.6, 3000)

    density = comoving_density_distribution(z, **params) / comoving_volume_weight(cosmo, z)

    ax.plot(
        z,
        density,
        color=color,
        linewidth=1.8,
        label=rf"$\sigma_0={sigma0:g}$",
    )

ax.plot([], [], "k--", label="Native intervals")
ax.plot([], [], "k-", label="Log-cubic reconstruction")

ax.set_yscale("log")
ax.set_xlabel(r"$z$")
ax.set_ylabel(r"$\bar{n}_{\mathrm{com}}(z)$ [Mpc$^{-3}$]")
ax.set_xlim(0.0, 4.6)
ax.legend(frameon=True, framealpha=1.0, facecolor="white")

fig.tight_layout()
plt.show()
