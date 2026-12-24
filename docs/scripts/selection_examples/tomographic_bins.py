import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from binny.nz import nz_model
from binny.style import palette
from binny.tomography import build_tomography_from_spec

z = np.linspace(0.0, 3.0, 601)

nz = nz_model(
    "smail",
    z,
    z0=0.5,
    alpha=2.0,
    beta=1.5,
)

tomo = build_tomography_from_spec(
    z=z,
    nz=nz,
    tomo_spec={
        "kind": "photoz",
        "bins": {
            "scheme": "equipopulated",
            "n_bins": 5,
        },
        "uncertainties": {
            "scatter_scale": 0.05,
        },
        "normalize_bins": True,
    },
    include_tomo_metadata=True,
)

keys = sorted(tomo.bins)
colors = palette[: len(keys)]

fig, ax = plt.subplots(
    figsize=(8.0, 4.2),
    layout="constrained",
)

handles = []

for pos, (i, color) in enumerate(zip(keys, colors, strict=True)):
    curve = tomo.bins[i]

    ax.fill_between(
        tomo.z,
        0.0,
        curve,
        color=color,
        alpha=0.65,
        linewidth=0,
        zorder=10 + pos,
    )

    ax.plot(
        tomo.z,
        curve,
        color="k",
        linewidth=1.8,
        zorder=20 + pos,
    )

    handles.append(
        Patch(
            facecolor=color,
            edgecolor="k",
            alpha=0.65,
            label=f"Bin {i}",
        )
    )

ax.axhline(
    0,
    color="k",
    linewidth=2.2,
    zorder=1000,
)

ax.set(
    xlabel="Redshift $z$",
    ylabel=r"Normalized $n_i(z)$",
    ylim=(0, None),
)

ax.legend(
    handles=handles,
    loc="upper right",
    ncol=1,
)

plt.show()
