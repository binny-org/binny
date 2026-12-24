.. |logo| image:: ../../_static/assets/logo.png
   :alt: logo
   :width: 32px

|logo| PSF-dependent source selection
=====================================

For the theoretical background, see :doc:`/theory/calibration/psf_selection`.

Weak lensing source samples are affected not only by survey depth but also
by image quality.

For a fixed limiting magnitude, galaxies become progressively harder to
measure as the point-spread function (PSF) grows relative to the intrinsic
galaxy size. As a result, changes in PSF size can alter both the selected
source density and the redshift distribution of galaxies available for
cosmological analyses.

Binny provides
:func:`binny.calibration.calibrate_psf_depth_from_mock`
to estimate these effects directly from mock catalogs.

Given true galaxy redshifts, apparent magnitudes, intrinsic galaxy
half-light radii, and optionally ellipticities,
the calibration computes:

- PSF-dependent source-selection weights,
- selection-weighted source densities,
- redshift distributions,
- joint depth–PSF selection grids.

The resulting calibration can be used to propagate image-quality changes
into weak-lensing forecasts.

Galaxy geometry and PSF resolution
----------------------------------

At fixed intrinsic semi-major half-light radius, elliptical galaxies
have smaller second-moment traces than circular galaxies. Their
resolution factors are consequently smaller for the same circular PSF.

The following example compares resolution factors for different
ellipticities and verifies the equivalence of Gaussian PSF size
conventions.

.. plot::
   :include-source: True
   :width: 700

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.calibration import resolution_factor
   from binny.style import palette
   from binny.utils.geometry import fwhm_to_hlr

   r_gal = np.linspace(0.0, 1.5, 500)
   fwhm = 0.7
   hlr = float(fwhm_to_hlr(fwhm))

   ellipticities = [0.0, 0.3, 0.6, 0.9]

   fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=300)

   for color, e in zip(palette[:4], ellipticities, strict=True):
       resolution = resolution_factor(
           r_gal,
           fwhm,
           ellipticity=e,
           psf_size_kind="fwhm",
       )

       resolution_hlr = resolution_factor(
           r_gal,
           hlr,
           ellipticity=e,
           psf_size_kind="hlr",
       )

       np.testing.assert_allclose(resolution, resolution_hlr)

       ax.plot(
           r_gal,
           resolution,
           color=color,
           lw=3.0,
           label=rf"$e={e:.1f}$",
       )

   ax.set_xlabel(r"Galaxy semi-major HLR $a$ [arcsec]")
   ax.set_ylabel(r"Resolution factor $R$")
   ax.set_title("Galaxy geometry and PSF resolution")
   ax.set_ylim(0.0, 1.0)
   ax.legend(frameon=False)

   plt.tight_layout()


Synthetic mock catalog
----------------------

For demonstration purposes we construct a simple mock galaxy sample with
redshifts, magnitudes, intrinsic semi-major half-light radii, and
ellipticities.

For illustration, galaxy axis ratios are drawn uniformly between
0.2 and 1.0. This is a synthetic population rather than an empirical
model of galaxy morphology. All angular sizes are expressed in arcseconds,
and PSF sizes are specified as Gaussian FWHM.

The galaxy-size distribution is chosen such that high-redshift galaxies
are typically smaller on the sky, making them more susceptible to PSF
selection effects.

.. plot::
   :include-source: True
   :width: 700

   import matplotlib.pyplot as plt
   import numpy as np
   from matplotlib.colors import to_rgba

   from binny.style import palette

   rng = np.random.default_rng(42)

   n_gal = 50000

   z_true = rng.gamma(shape=2.0, scale=0.45, size=n_gal)
   z_true = z_true[(z_true >= 0.0) & (z_true <= 3.0)]

   mag = 22.0 + 2.1 * z_true + rng.normal(
       0.0,
       0.4,
       size=z_true.size,
   )

   r_gal = (
       0.7 / (1.0 + z_true)
       + rng.normal(0.0, 0.08, size=z_true.size)
   )
   r_gal = np.clip(r_gal, 0.05, None)

   q = rng.uniform(0.2, 1.0, size=z_true.size)
   ellipticity = (1.0 - q) / (1.0 + q)

   color = palette[1]

   fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=300)

   ax.scatter(
       z_true,
       r_gal,
       s=6,
       color=to_rgba(color, 0.25),
       edgecolors="none",
   )

   ax.set_xlabel(r"True redshift $z$")
   ax.set_ylabel(r"Galaxy semi-major HLR $a$ [arcsec]")
   ax.set_title("Synthetic mock galaxy sizes")

   plt.tight_layout()


PSF-dependent redshift distributions
------------------------------------

Increasing the PSF size changes the weighted source sample. In this
synthetic example, larger PSFs preferentially remove smaller galaxies,
which changes the normalized redshift distribution.

.. plot::
   :include-source: True
   :width: 700

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette

   from binny.calibration import (
       calibrate_psf_depth_from_mock,
       fit_smail_params_from_mock,
   )
   from binny.nz import nz_model

   rng = np.random.default_rng(42)

   n_gal = 50000

   z_true = rng.gamma(shape=2.0, scale=0.45, size=n_gal)
   z_true = z_true[(z_true >= 0.0) & (z_true <= 3.0)]

   mag = 22.0 + 2.1 * z_true + rng.normal(
       0.0,
       0.4,
       size=z_true.size,
   )

   r_gal = (
       0.7 / (1.0 + z_true)
       + rng.normal(0.0, 0.08, size=z_true.size)
   )
   r_gal = np.clip(r_gal, 0.05, None)

   q = rng.uniform(0.2, 1.0, size=z_true.size)
   ellipticity = (1.0 - q) / (1.0 + q)

   maglim = 25.0
   r_psf_values = np.array([0.35, 0.50, 0.65, 0.80])
   z_edges = np.linspace(0.0, 3.0, 41)

   result = calibrate_psf_depth_from_mock(
       z_true=z_true,
       mag=mag,
       r_gal=r_gal,
       ellipticity=ellipticity,
       psf_size_kind="fwhm",
       maglims=np.array([maglim]),
       r_psf_values=r_psf_values,
       area_deg2=100.0,
       z_edges=z_edges,
       selection_kind="sigmoid",
       normalize_nz=True,
   )

   colors = palette[:len(r_psf_values)]

   fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)

   for color, row in zip(colors, result["results"], strict=True):
       if np.isclose(row["maglim"], maglim):
           ax.stairs(
               row["nz"],
               z_edges,
               color=color,
               linewidth=3.0,
               label=rf"PSF FWHM $={row['r_psf']:.2f}$ arcsec",
           )

   ax.set_xlabel(r"Redshift $z$")
   ax.set_ylabel(r"Normalized $n(z)$")
   ax.set_title(r"PSF-dependent source redshift distributions")
   ax.legend(frameon=False)

   plt.tight_layout()


Smail fits to PSF-dependent redshift distributions
--------------------------------------------------

The calibrated PSF-dependent samples can also be compressed into smooth
analytic Smail distributions. This is useful when a forecast needs a compact
parametric representation of the PSF-dependent source sample.

.. plot::
   :include-source: True
   :width: 700

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette

   from binny.calibration import (
       calibrate_psf_depth_from_mock,
       fit_smail_params_from_mock,
   )
   from binny.nz import nz_model

   rng = np.random.default_rng(42)

   n_gal = 50000

   z_true = rng.gamma(shape=2.0, scale=0.45, size=n_gal)
   z_true = z_true[(z_true >= 0.0) & (z_true <= 3.0)]

   mag = 22.0 + 2.1 * z_true + rng.normal(
       0.0,
       0.4,
       size=z_true.size,
   )

   r_gal = (
       0.7 / (1.0 + z_true)
       + rng.normal(0.0, 0.08, size=z_true.size)
   )
   r_gal = np.clip(r_gal, 0.05, None)

   q = rng.uniform(0.2, 1.0, size=z_true.size)
   ellipticity = (1.0 - q) / (1.0 + q)

   maglim = 25.0
   r_psf_values = np.array([0.35, 0.50, 0.65, 0.80])
   z_edges = np.linspace(0.0, 3.0, 41)

   result = calibrate_psf_depth_from_mock(
       z_true=z_true,
       mag=mag,
       r_gal=r_gal,
       ellipticity=ellipticity,
       psf_size_kind="fwhm",
       maglims=np.array([maglim]),
       r_psf_values=r_psf_values,
       area_deg2=100.0,
       z_edges=z_edges,
       selection_kind="sigmoid",
       normalize_nz=True,
   )

   colors = palette[:len(r_psf_values)]

   z_fine = np.linspace(0.0, 3.0, 600)

   fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)

   for color, row in zip(colors, result["results"], strict=True):
       if not np.isclose(row["maglim"], maglim):
           continue

       smail_result = fit_smail_params_from_mock(
           row["z"],
           weights=row["weights"],
           z_max=3.0,
       )

       if not smail_result["ok"]:
           continue

       params = smail_result["params"]

       nz_fit = nz_model(
           "smail",
           z_fine,
           z0=params["z0"],
           alpha=params["alpha"],
           beta=params["beta"],
           normalize=True,
       )

       ax.stairs(
           row["nz"],
           z_edges,
           color=color,
           linewidth=1.5,
           alpha=0.35,
       )

       ax.plot(
           z_fine,
           nz_fit,
           color=color,
           lw=3.0,
           label=rf"PSF FWHM $={row['r_psf']:.2f}$ arcsec",
       )

   ax.set_xlabel(r"Redshift $z$")
   ax.set_ylabel(r"Normalized $n(z)$")
   ax.set_title(r"Smail fits to PSF-dependent source distributions")
   ax.legend(frameon=False)

   plt.tight_layout()


Hard-cut versus sigmoid Smail fits
----------------------------------

The choice of PSF-selection model can also be propagated into the fitted
Smail representation. A hard cut gives a binary selected sample, while the
sigmoid model keeps the same galaxies with continuous shear-selection weights.
This comparison shows how both assumptions change the calibrated
redshift distribution and its smooth Smail fit.

.. plot::
   :include-source: True
   :width: 700

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette

   from binny.calibration import (
       calibrate_psf_depth_from_mock,
       fit_smail_params_from_mock,
   )
   from binny.nz import nz_model

   rng = np.random.default_rng(42)

   n_gal = 50000

   z_true = rng.gamma(shape=2.0, scale=0.45, size=n_gal)
   z_true = z_true[(z_true >= 0.0) & (z_true <= 3.0)]

   mag = 22.0 + 2.1 * z_true + rng.normal(
       0.0,
       0.4,
       size=z_true.size,
   )

   r_gal = (
       0.7 / (1.0 + z_true)
       + rng.normal(0.0, 0.08, size=z_true.size)
   )
   r_gal = np.clip(r_gal, 0.05, None)

   q = rng.uniform(0.2, 1.0, size=z_true.size)
   ellipticity = (1.0 - q) / (1.0 + q)

   maglim = 25.0
   r_psf = 0.65
   z_edges = np.linspace(0.0, 3.0, 41)
   z_fine = np.linspace(0.0, 3.0, 600)

   colors = [palette[1], palette[3]]

   fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)

   for color, selection_kind in zip(colors, ["hard", "sigmoid"], strict=True):
       result = calibrate_psf_depth_from_mock(
           z_true=z_true,
           mag=mag,
           r_gal=r_gal,
           ellipticity=ellipticity,
           psf_size_kind="fwhm",
           maglims=np.array([maglim]),
           r_psf_values=np.array([r_psf]),
           area_deg2=100.0,
           z_edges=z_edges,
           selection_kind=selection_kind,
           normalize_nz=True,
       )

       row = result["results"][0]

       smail_result = fit_smail_params_from_mock(
           row["z"],
           weights=row["weights"],
           z_max=3.0,
       )

       if not smail_result["ok"]:
           continue

       params = smail_result["params"]

       nz_fit = nz_model(
           "smail",
           z_fine,
           z0=params["z0"],
           alpha=params["alpha"],
           beta=params["beta"],
           normalize=True,
       )

       ax.stairs(
           row["nz"],
           z_edges,
           color=color,
           linewidth=1.5,
           alpha=0.35,
       )

       ax.plot(
           z_fine,
           nz_fit,
           color=color,
           lw=3.0,
           label=selection_kind,
       )

   ax.set_xlabel(r"Redshift $z$")
   ax.set_ylabel(r"Normalized $n(z)$")
   ax.set_title(r"Hard-cut and sigmoid PSF-selection Smail fits")
   ax.legend(frameon=False)

   plt.tight_layout()


Selected source density
-----------------------

The same calibration also returns the selection-weighted source density
for each combination of limiting magnitude and PSF size.

For a fixed limiting magnitude, the selected source density decreases as
the PSF becomes larger.

.. plot::
   :include-source: True
   :width: 700

   import matplotlib.pyplot as plt
   import numpy as np
   from matplotlib.colors import to_rgba

   from binny.style import palette

   from binny.calibration import (
       calibrate_psf_depth_from_mock,
       fit_smail_params_from_mock,
   )
   from binny.nz import nz_model

   rng = np.random.default_rng(42)

   n_gal = 50000

   z_true = rng.gamma(shape=2.0, scale=0.45, size=n_gal)
   z_true = z_true[(z_true >= 0.0) & (z_true <= 3.0)]

   mag = 22.0 + 2.1 * z_true + rng.normal(
       0.0,
       0.4,
       size=z_true.size,
   )

   r_gal = (
       0.7 / (1.0 + z_true)
       + rng.normal(0.0, 0.08, size=z_true.size)
   )
   r_gal = np.clip(r_gal, 0.05, None)

   q = rng.uniform(0.2, 1.0, size=z_true.size)
   ellipticity = (1.0 - q) / (1.0 + q)

   maglim = 25.0
   r_psf_values = np.linspace(0.3, 1.0, 12)
   z_edges = np.linspace(0.0, 3.0, 41)

   result = calibrate_psf_depth_from_mock(
       z_true=z_true,
       mag=mag,
       r_gal=r_gal,
       ellipticity=ellipticity,
       psf_size_kind="fwhm",
       maglims=np.array([maglim]),
       r_psf_values=r_psf_values,
       area_deg2=100.0,
       z_edges=z_edges,
       selection_kind="sigmoid",
       normalize_nz=True,
   )

   psf = []
   n_selected = []

   for row in result["results"]:
       if np.isclose(row["maglim"], maglim):
           psf.append(row["r_psf"])
           n_selected.append(row["n_selected_arcmin2"])

   color = palette[3]

   fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=300)

   ax.plot(
       psf,
       n_selected,
       color="k",
       lw=2.0,
       zorder=1,
   )
   ax.scatter(
       psf,
       n_selected,
       s=70,
       color=to_rgba(color, 0.65),
       edgecolor="k",
       linewidth=2.0,
       zorder=2,
   )

   ax.set_xlabel(r"PSF FWHM [arcsec]")
   ax.set_ylabel(r"$n_{\rm selected}$ [arcmin$^{-2}$]")
   ax.set_title(r"Selected source density versus PSF size")

   plt.tight_layout()


Joint depth--PSF selection grid
-------------------------------

The calibration can also be evaluated across both limiting magnitude and
PSF size. This gives a compact grid describing how image quality and survey
depth jointly affect the selected weak-lensing source sample.

.. plot::
   :include-source: True
   :width: 700

   import matplotlib.pyplot as plt
   import numpy as np
   from matplotlib.colors import ListedColormap

   from binny.style import cmap

   from binny.calibration import (
       calibrate_psf_depth_from_mock,
       fit_smail_params_from_mock,
   )
   from binny.nz import nz_model

   rng = np.random.default_rng(42)

   n_gal = 50000

   z_true = rng.gamma(shape=2.0, scale=0.45, size=n_gal)
   z_true = z_true[(z_true >= 0.0) & (z_true <= 3.0)]

   mag = 22.0 + 2.1 * z_true + rng.normal(
       0.0,
       0.4,
       size=z_true.size,
   )

   r_gal = (
       0.7 / (1.0 + z_true)
       + rng.normal(0.0, 0.08, size=z_true.size)
   )
   r_gal = np.clip(r_gal, 0.05, None)

   q = rng.uniform(0.2, 1.0, size=z_true.size)
   ellipticity = (1.0 - q) / (1.0 + q)

   maglims = np.array([23.0, 23.5, 24.0, 24.5, 25.0])
   r_psf_values = np.array([0.35, 0.50, 0.65, 0.80, 0.95])
   z_edges = np.linspace(0.0, 3.0, 41)

   result = calibrate_psf_depth_from_mock(
       z_true=z_true,
       mag=mag,
       r_gal=r_gal,
       ellipticity=ellipticity,
       psf_size_kind="fwhm",
       maglims=maglims,
       r_psf_values=r_psf_values,
       area_deg2=100.0,
       z_edges=z_edges,
       selection_kind="sigmoid",
       normalize_nz=True,
   )

   grid = np.full(
       (len(r_psf_values), len(maglims)),
       np.nan,
   )

   for row in result["results"]:
       i = np.where(np.isclose(r_psf_values, row["r_psf"]))[0][0]
       j = np.where(np.isclose(maglims, row["maglim"]))[0][0]
       grid[i, j] = row["n_selected_arcmin2"]

   base = cmap
   colors = base(np.linspace(0.05, 0.95, 256))
   colors[:, -1] = 0.6
   cmap_transparent = ListedColormap(colors)

   fig, ax = plt.subplots(figsize=(7.8, 5.2), dpi=300)

   im = ax.imshow(
       grid,
       origin="lower",
       aspect="auto",
       cmap=cmap_transparent,
       interpolation="none",
   )

   n_rows, n_cols = grid.shape

   ax.set_xticks(np.arange(n_cols))
   ax.set_yticks(np.arange(n_rows))
   ax.set_xticklabels([f"{m:.1f}" for m in maglims])
   ax.set_yticklabels([f"{r:.2f}" for r in r_psf_values])

   ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
   ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
   ax.grid(which="minor", color="k", linestyle="-", linewidth=2)
   ax.tick_params(which="minor", bottom=False, left=False)

   for i in range(n_rows):
       for j in range(n_cols):
           ax.text(
               j,
               i,
               f"{grid[i, j]:.2f}",
               ha="center",
               va="center",
               fontsize=12,
               color="k",
           )

   ax.set_xlabel(r"Limiting magnitude $m_{\rm lim}$")
   ax.set_ylabel(r"PSF FWHM [arcsec]")
   ax.set_title(r"$n_{\rm selected}$ across depth and PSF size")

   plt.colorbar(
       im,
       ax=ax,
       label=r"$n_{\rm selected}$ [arcmin$^{-2}$]",
   )

   plt.tight_layout()


Smooth PSF selection weights
----------------------------

The PSF-dependent selection can be modelled either as a hard resolution cut
or as a smooth sigmoid transition.

The hard cut keeps or removes galaxies abruptly once their resolution factor
crosses the selection threshold. The sigmoid model instead assigns continuous
weights between zero and one, giving a smoother approximation to how shear
measurement efficiency changes as galaxies become less resolved relative to
the PSF. Both selection models below use a fixed galaxy ellipticity of 0.4.

.. plot::
   :include-source: True
   :width: 700

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import palette

   from binny.calibration import shear_selection_weight

   r_gal = np.linspace(0.05, 1.5, 500)
   r_psf = 0.65

   hard = shear_selection_weight(
       r_gal,
       r_psf=r_psf,
       ellipticity=0.4,
       psf_size_kind="fwhm",
       r_min=0.3,
       kind="hard",
   )

   sigmoid = shear_selection_weight(
       r_gal,
       r_psf=r_psf,
       ellipticity=0.4,
       psf_size_kind="fwhm",
       r_min=0.3,
       kind="sigmoid",
       width=0.05,
   )

   colors = [palette[1], palette[3]]

   fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=300)

   ax.plot(
       r_gal,
       hard,
       color=colors[0],
       lw=3,
       ls="-",
       label="hard cut",
   )

   ax.plot(
       r_gal,
       sigmoid,
       color=colors[1],
       lw=3.0,
       label="sigmoid selection",
   )

   ax.set_xlabel(r"Galaxy semi-major HLR $a$ [arcsec]")
   ax.set_ylabel("Selection weight")
   ax.set_title(r"PSF-dependent shear-selection weight")
   ax.legend(frameon=False)

   plt.tight_layout()


Notes
-----

- Increasing PSF size preferentially removes compact galaxies.
- This can change both :math:`n_{\rm selected}` and the source redshift distribution.
- Here, :math:`n_{\rm selected}` denotes the magnitude- and PSF-selection-weighted
  source density and should not be confused with the noise-equivalent weak-lensing
  effective number density :math:`n_{\rm eff}`.
- The effect can depend on survey depth because deeper samples contain fainter
  and often smaller galaxies.
- The calibration is useful for propagating image-quality assumptions into
  weak-lensing forecasts.
