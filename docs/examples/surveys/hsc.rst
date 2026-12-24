HSC
===

Binny provides the released tomographic redshift distributions
from the Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP),
including Year 1 and Year 3 cosmic shear source samples and
the spectroscopic lens samples used in the HSC Year 3 joint
cosmological analysis with SDSS/BOSS.

The original numerical values and redshift grids are preserved.
Normalization and custom tomographic binning are performed
separately by Binny.

.. list-table:: Available HSC galaxy samples.
   :header-rows: 1
   :widths: 22 10 12 8 13 35
   :class: binny-table compact-table

   * - Sample
     - Year
     - Role
     - Bins
     - Area (deg²)
     - Reference
   * - HSC Y1
     - ``y1``
     - Source
     - 4
     - 136.9
     - `Hamana et al. <https://arxiv.org/abs/1906.06041>`_
   * - HSC Y3
     - ``y3``
     - Source
     - 4
     - 416.97
     - `Li et al. <https://arxiv.org/abs/2304.00702>`_
   * - HSC Y3 SDSS-BOSS
     - ``y3``
     - Lens
     - 3
     - —
     - `Zhang et al. <https://arxiv.org/abs/2507.01386>`_

The quoted source survey areas correspond to the respective
cosmic shear analyses. The HSC source footprint should not
be interpreted as the footprint of the SDSS/BOSS lens sample.

Redshift calibration
--------------------

The HSC Year 1 source distributions are calibrated through
reweighting of the COSMOS reference population in photometric
space.

The HSC Year 3 source distributions use photometric and
clustering redshift information. The clustering calibration
provides different levels of redshift coverage for the
individual tomographic samples.

The SDSS/BOSS lens distributions are released spectroscopic
redshift histograms.

.. list-table:: Redshift estimation and calibration.
   :header-rows: 1
   :widths: 20 25 55
   :class: binny-table compact-table

   * - Sample
     - Redshift estimator
     - Distribution calibration
   * - HSC Y1 source
     - Ephor AB
     - COSMOS reweighting
   * - HSC Y3 source
     - DNNz
     - Photometric and clustering redshift calibration
   * - HSC Y3 lens
     - Spectroscopic redshift
     - Released galaxy-count histograms

Binny uses the calibrated distributions directly and does not
rerun the original redshift calibration pipelines.

Tomographic sample selection
----------------------------

Both HSC source samples use the photometric redshift
selection boundaries

.. math::

   z_{\mathrm{phot}} =
   \{0.3, 0.6, 0.9, 1.2, 1.5\}.

These boundaries describe the original photometric selection,
not the support of the calibrated true-redshift distributions.

The spectroscopic lens sample comprises three distinct
SDSS/BOSS galaxy populations.

.. list-table:: Spectroscopic lens selection.
   :header-rows: 1
   :class: binny-table compact-table

   * - Sample
     - Redshift interval
     - Absolute magnitude upper limit
   * - LOWZ
     - 0.15–0.35
     - -21.5
   * - CMASS1
     - 0.43–0.55
     - -21.9
   * - CMASS2
     - 0.55–0.70
     - -22.2

The absolute magnitude limits are expressed in
:math:`M_i - 5\log_{10}(h)`.

The original lens selection contains a gap between the
LOWZ and CMASS samples.

.. dropdown:: Show HSC YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/hsc_survey_specs.yaml
      :language: yaml

Data access and reproducibility
-------------------------------

The HSC Year 1 source distributions originate from the
`corrected cosmic shear data release
<https://sci.nao.ac.jp/MEMBER/hamana/HSC16aCSTPCFbugfix/>`_.

The HSC Year 3 source and lens distributions are extracted from
the publicly accessible
`HSC Year 3 tomographic data-sharing repository
<https://github.com/ztq1996/hscy3-data-sharing>`_
associated with Zhang et al.

The original products can be downloaded through Binny:

.. code-block:: python

   from binny.surveys import download_hsc_data

   path = download_hsc_data(
       "y3",
       output_dir="data/hsc",
   )

Alternatively, the command-line interface downloads both releases:

.. code-block:: bash

   python -m binny.surveys.scripts.download_hsc --release all

Existing downloads are verified against their recorded SHA-256
checksums.

The original file names, download locations, checksums and
selected FITS extensions are retained in the survey metadata.

The full cosmological data vectors, covariance matrices and
original FITS products are not distributed with Binny.

Available presets
-----------------

.. code-block:: python

   from pprint import pprint
   from binny.surveys import list_survey_presets

   pprint(list_survey_presets("hsc"))

Loading the released tomography
-------------------------------

The released distributions can be loaded directly without
specifying a parametric redshift distribution or photometric
redshift uncertainty model.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       "hsc",
       year="y3",
       role="source",
       include_tomo_metadata=True,
       include_survey_metadata=True,
   )

   z = result.z
   nz = result.nz
   bins = result.bins

Each tomographic distribution is normalized independently
by default.

Released tomographic redshift distributions
-------------------------------------------

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.surveys import build_survey_tomography
   from binny.style import get_colors

   samples = [
       ("y1", "source", "HSC Y1 source"),
       ("y3", "source", "HSC Y3 source"),
       ("y3", "lens", "HSC Y3 SDSS-BOSS lens"),
   ]

   fig, axes = plt.subplots(1, 3, figsize=(14, 4))

   for ax, (year, role, title) in zip(axes, samples, strict=True):
       result = build_survey_tomography(
           "hsc",
           year=year,
           role=role,
       )

       colors = get_colors(result.n_bins)

       for (i, curve), color in zip(
           result.bins.items(), colors, strict=True
       ):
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

       ax.axhline(0.0, color="k", linewidth=2.0)
       ax.set_xlim(
           (0.0, 3.5) if role == "source" else (0.1, 0.75)
       )
       ax.set_ylim(bottom=0.0)
       ax.set_xlabel(r"$z$")
       ax.set_ylabel(r"$n_i(z)$")
       ax.set_title(title)

       legend = ax.legend(
           loc="upper right",
           frameon=True,
           framealpha=1.0,
           facecolor="white",
           fontsize=9,
       )
       legend.set_zorder(10000)

   fig.tight_layout()
   plt.show()


.. dropdown:: Show released tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt

      from binny.surveys import build_survey_tomography
      from binny.style import get_colors

      samples = [
          ("y1", "source", "HSC Y1 source"),
          ("y3", "source", "HSC Y3 source"),
          ("y3", "lens", "HSC Y3 SDSS-BOSS lens"),
      ]

      fig, axes = plt.subplots(1, 3, figsize=(14, 4))

      for ax, (year, role, title) in zip(axes, samples, strict=True):
          result = build_survey_tomography(
              "hsc",
              year=year,
              role=role,
          )

          colors = get_colors(result.n_bins)

          for (i, curve), color in zip(
              result.bins.items(), colors, strict=True
          ):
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

          ax.axhline(0.0, color="k", linewidth=2.0)
          ax.set_xlim(
              (0.0, 3.5) if role == "source" else (0.1, 0.75)
          )
          ax.set_ylim(bottom=0.0)
          ax.set_xlabel(r"$z$")
          ax.set_ylabel(r"$n_i(z)$")
          ax.set_title(title)

          legend = ax.legend(
              loc="upper right",
              frameon=True,
              framealpha=1.0,
              facecolor="white",
              fontsize=9,
          )
          legend.set_zorder(10000)

      fig.tight_layout()
      plt.show()

The HSC Year 1 source distributions extend to approximately
:math:`z=6`, while the Year 3 source distributions extend to
:math:`z=4`.

The complete released grids are retained. Plotting limits do
not truncate or otherwise modify the underlying distributions.

Parent redshift distributions
-----------------------------

A parent redshift distribution can be reconstructed from
normalized tomographic distributions using relative population
weights:

.. math::

   n(z) =
   \frac{\sum_i w_i n_i(z)}{\sum_i w_i}.

For the HSC Year 3 spectroscopic lens sample, the released
galaxy counts provide the relative population weights.

For the HSC source samples, the appropriate population
weights are not available in the extracted products.
The default parent is therefore the sum of the original
released distributions.

Raw galaxy counts, effective number densities and statistical
shear weight sums are not generally interchangeable.

The reconstructed source distributions should not be interpreted
as independently calibrated non-tomographic source populations.

The following figure normalizes each parent curve to unit
integral for comparison.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.surveys import build_survey_tomography
   from binny.utils.normalization import normalize_1d
   from binny.style import get_colors

   samples = [
       ("y1", "source", "HSC Y1 (sum proxy)"),
       ("y3", "source", "HSC Y3 (sum proxy)"),
       ("y3", "lens", "HSC Y3 BOSS (count-weighted)"),
   ]

   fig, ax = plt.subplots(figsize=(9, 5))

   colors = get_colors(len(samples))

   for (year, role, label), color in zip(
       samples, colors, strict=True
   ):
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


.. dropdown:: Show parent distribution code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt

      from binny.surveys import build_survey_tomography
      from binny.utils.normalization import normalize_1d
      from binny.style import get_colors

      samples = [
          ("y1", "source", "HSC Y1 (sum proxy)"),
          ("y3", "source", "HSC Y3 (sum proxy)"),
          ("y3", "lens", "HSC Y3 BOSS (count-weighted)"),
      ]

      fig, ax = plt.subplots(figsize=(9, 5))

      colors = get_colors(len(samples))

      for (year, role, label), color in zip(
          samples, colors, strict=True
      ):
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

Custom tomographic binning
--------------------------

Custom source tomography
~~~~~~~~~~~~~~~~~~~~~~~~

The released HSC source distributions can be used to construct
alternative tomographic configurations.

Because the appropriate source population weights are not
available in the extracted products, this example explicitly
assigns equal weights to the original tomographic distributions.

These weights are illustrative and do not represent measured
HSC galaxy population fractions or statistical shear weights.

The custom boundaries operate in true-redshift space and do
not reproduce the original photometric redshift selection.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.surveys import build_survey_tomography
   from binny.style import get_colors

   years = {
       "y1": "HSC Y1",
       "y3": "HSC Y3",
   }

   schemes = {
       "equidistant": "Equidistant",
       "equal_number": "Equipopulated",
   }

   fig, axes = plt.subplots(
       len(years),
       len(schemes),
       figsize=(11.5, 8.5),
       sharex=True,
   )

   for row, (year, release) in enumerate(years.items()):
       original = build_survey_tomography(
           "hsc",
           year=year,
           role="source",
       )

       weights = {
           index: 1.0
           for index in original.bins
       }

       for col, (scheme, label) in enumerate(schemes.items()):
           ax = axes[row, col]

           result = build_survey_tomography(
               "hsc",
               year=year,
               role="source",
               overrides={
                   "kind": "deterministic",
                   "parent_bin_weights": weights,
                   "bins": {
                       "scheme": scheme,
                       "range": [0.025, 3.5],
                       "n_bins": 5,
                   },
                   "normalize_bins": False,
               },
           )

           colors = get_colors(result.n_bins)

           for (i, curve), color in zip(
               result.bins.items(), colors, strict=True
           ):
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
           ax.set_xlim(0.0, 3.5)
           ax.set_ylim(bottom=0.0)
           ax.set_xlabel(r"$z$")
           ax.set_ylabel(r"$n_i(z)$")
           ax.set_title(f"{release}: {label}")

           legend = ax.legend(
               loc="upper right",
               frameon=True,
               framealpha=1.0,
               facecolor="white",
               fontsize=9,
           )
           legend.set_zorder(10000)

   fig.tight_layout()
   plt.show()


.. dropdown:: Show custom source tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt

      from binny.surveys import build_survey_tomography
      from binny.style import get_colors

      years = {
          "y1": "HSC Y1",
          "y3": "HSC Y3",
      }

      schemes = {
          "equidistant": "Equidistant",
          "equal_number": "Equipopulated",
      }

      fig, axes = plt.subplots(
          len(years),
          len(schemes),
          figsize=(11.5, 8.5),
          sharex=True,
      )

      for row, (year, release) in enumerate(years.items()):
          original = build_survey_tomography(
              "hsc",
              year=year,
              role="source",
          )

          weights = {
              index: 1.0
              for index in original.bins
          }

          for col, (scheme, label) in enumerate(schemes.items()):
              ax = axes[row, col]

              result = build_survey_tomography(
                  "hsc",
                  year=year,
                  role="source",
                  overrides={
                      "kind": "deterministic",
                      "parent_bin_weights": weights,
                      "bins": {
                          "scheme": scheme,
                          "range": [0.025, 3.5],
                          "n_bins": 5,
                      },
                      "normalize_bins": False,
                  },
              )

              colors = get_colors(result.n_bins)

              for (i, curve), color in zip(
                  result.bins.items(), colors, strict=True
              ):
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
              ax.set_xlim(0.0, 3.5)
              ax.set_ylim(bottom=0.0)
              ax.set_xlabel(r"$z$")
              ax.set_ylabel(r"$n_i(z)$")
              ax.set_title(f"{release}: {label}")

              legend = ax.legend(
                  loc="upper right",
                  frameon=True,
                  framealpha=1.0,
                  facecolor="white",
                  fontsize=9,
              )
              legend.set_zorder(10000)

      fig.tight_layout()
      plt.show()

With ``normalize_bins=False``, the individual distributions
retain their relative population contributions.

Custom spectroscopic lens tomography
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The reconstructed SDSS/BOSS lens population can be used
directly with Binny's custom binning algorithms.

The following example constructs six equipopulated bins
from the released lens population.

.. code-block:: python

   result = build_survey_tomography(
       "hsc",
       year="y3",
       role="lens",
       overrides={
           "kind": "deterministic",
           "bins": {
               "scheme": "equal_number",
               "range": [0.11, 0.74],
               "n_bins": 6,
           },
           "normalize_bins": False,
       },
   )

These custom bins do not reproduce the original LOWZ and
CMASS sample definitions.

With ``normalize_bins=False``, the tomographic curves retain
their relative population contributions.

Equidistant and equipopulated lens bins
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.surveys import build_survey_tomography
   from binny.style import get_colors

   schemes = {
       "equidistant": "Equidistant",
       "equal_number": "Equipopulated",
   }

   fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

   for ax, (scheme, label) in zip(
       axes, schemes.items(), strict=True
   ):
       result = build_survey_tomography(
           "hsc",
           year="y3",
           role="lens",
           overrides={
               "kind": "deterministic",
               "bins": {
                   "scheme": scheme,
                   "range": [0.11, 0.74],
                   "n_bins": 6,
               },
               "normalize_bins": False,
           },
       )

       colors = get_colors(result.n_bins)

       for (i, curve), color in zip(
           result.bins.items(), colors, strict=True
       ):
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
       ax.set_xlim(0.1, 0.75)
       ax.set_ylim(bottom=0.0)
       ax.set_xlabel(r"$z$")
       ax.set_ylabel(r"$n_i(z)$")
       ax.set_title(label)

       legend = ax.legend(
           loc="upper right",
           frameon=True,
           framealpha=1.0,
           facecolor="white",
           fontsize=9,
       )
       legend.set_zorder(10000)

   fig.tight_layout()
   plt.show()


.. dropdown:: Show custom lens tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt

      from binny.surveys import build_survey_tomography
      from binny.style import get_colors

      schemes = {
          "equidistant": "Equidistant",
          "equal_number": "Equipopulated",
      }

      fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

      for ax, (scheme, label) in zip(
          axes, schemes.items(), strict=True
      ):
          result = build_survey_tomography(
              "hsc",
              year="y3",
              role="lens",
              overrides={
                  "kind": "deterministic",
                  "bins": {
                      "scheme": scheme,
                      "range": [0.11, 0.74],
                      "n_bins": 6,
                  },
                  "normalize_bins": False,
              },
          )

          colors = get_colors(result.n_bins)

          for (i, curve), color in zip(
              result.bins.items(), colors, strict=True
          ):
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
          ax.set_xlim(0.1, 0.75)
          ax.set_ylim(bottom=0.0)
          ax.set_xlabel(r"$z$")
          ax.set_ylabel(r"$n_i(z)$")
          ax.set_title(label)

          legend = ax.legend(
              loc="upper right",
              frameon=True,
              framealpha=1.0,
              facecolor="white",
              fontsize=9,
          )
          legend.set_zorder(10000)

      fig.tight_layout()
      plt.show()

Supplying source population weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Custom binning of the HSC source samples requires explicitly
supplied population weights or an independent parent redshift
distribution.

.. code-block:: python

   def custom_hsc_source(year, weights, n_bins=6):
       return build_survey_tomography(
           "hsc",
           year=year,
           role="source",
           overrides={
               "kind": "deterministic",
               "parent_bin_weights": weights,
               "bins": {
                   "scheme": "equal_number",
                   "range": [0.025, 3.5],
                   "n_bins": n_bins,
               },
               "normalize_bins": False,
           },
       )

The weights use the zero-based indices of the original
released tomographic bins.

The user must supply weights appropriate to the population
being reconstructed. Alternatively, an independently
calibrated parent distribution can be supplied through
the ``nz`` override.

Binning in redshift and comoving distance
-----------------------------------------

Tomographic boundaries can be defined in redshift :math:`z`
or comoving radial distance :math:`\chi`.

Comoving distances are calculated using the fiducial flat
:math:`\Lambda\mathrm{CDM}` cosmology provided by PyCCL.

The transformation preserves galaxy population fractions:

.. math::

   n_\chi(\chi)\,\mathrm{d}\chi = n_z(z)\,\mathrm{d}z.

Equidistant binning depends on the chosen coordinate, whereas
equipopulated binning is invariant under a monotonic coordinate
transformation up to numerical integration and interpolation
accuracy.

For the source samples, equal parent population weights are
used for illustration. For the spectroscopic lens sample,
the released galaxy counts are used.

All panels display the resulting distributions in redshift
space without independently normalizing the individual bins.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from binny.axes import (
       equidistant_chi_edges,
       equal_number_edges,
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
           2, 2,
           figsize=(11.5, 8.5),
           sharex=True,
           sharey=True,
       )

       for ax, (title, bins) in zip(
           axes.flat, examples, strict=True
       ):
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

           for (i, curve), color in zip(
               result.bins.items(), colors, strict=True
           ):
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


.. dropdown:: Show redshift and comoving-distance binning code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np
      import pyccl as ccl

      from binny.axes import (
          equidistant_chi_edges,
          equal_number_edges,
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
              2, 2,
              figsize=(11.5, 8.5),
              sharex=True,
              sharey=True,
          )

          for ax, (title, bins) in zip(
              axes.flat, examples, strict=True
          ):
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

              for (i, curve), color in zip(
                  result.bins.items(), colors, strict=True
              ):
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

Survey properties
-----------------

The available observational and calibration properties
are retained in the survey configuration.

.. code-block:: python

   from pprint import pprint

   result = build_survey_tomography(
       "hsc",
       year="y3",
       role="source",
       include_survey_metadata=True,
   )

   pprint(result.spec["sample_properties"])

Effective number density
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Published source effective number densities.
   :header-rows: 1
   :class: binny-table compact-table

   * - Sample
     - Per-bin density (arcmin⁻²)
     - Total (arcmin⁻²)
   * - HSC Y1
     - 6.1, 6.1, 4.6, 2.7
     - 19.5
   * - HSC Y3
     - 3.77, 5.07, 4.00, 2.12
     - 14.96

The HSC Year 1 total is the sum of the published rounded
per-bin densities.

The HSC Year 3 analysis additionally reports an effective
per-component shear dispersion of 0.236.

This quantity is stored separately from intrinsic
ellipticity dispersion. The two quantities should not
be interpreted as interchangeable.

Spectroscopic lens population
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Released SDSS/BOSS lens population statistics.
   :header-rows: 1
   :class: binny-table compact-table

   * - Sample
     - Galaxy count
     - Approximate comoving density (h³ Mpc⁻³)
   * - LOWZ
     - 119978
     - 1.8e-4
   * - CMASS1
     - 89980
     - 7.4e-5
   * - CMASS2
     - 91279
     - 4.5e-5

The released lens sample contains 301237 galaxies.

The galaxy counts are obtained from the original FITS
headers and agree with the sums of the corresponding
released redshift histograms.

Analysis metadata
-----------------

The HSC configuration includes selected published analysis
scale cuts for Fourier-space cosmic shear and the joint
three-probe cosmological analysis.

.. list-table:: Selected HSC Year 3 analysis scale cuts.
   :header-rows: 1
   :class: binny-table compact-table

   * - Analysis
     - Observable
     - Scale range
   * - Fourier-space cosmic shear
     - Angular power spectrum
     - 300–1800
   * - 3x2pt
     - Cosmic shear xi+
     - 7.1–56.6 arcmin
   * - 3x2pt
     - Cosmic shear xi-
     - 31.2–248 arcmin
   * - 3x2pt
     - Galaxy-galaxy lensing
     - 2–70 h⁻¹ Mpc

The joint analysis excludes the LOWZ–source-bin-1 and
CMASS1–source-bin-1 galaxy-galaxy lensing combinations.

Published correlation exclusions retain the original
one-based bin numbering.

.. code-block:: python

   result = build_survey_tomography(
       "hsc",
       year="y3",
       role="source",
       include_survey_metadata=True,
   )

   analysis = result.survey_metadata["survey_meta"]["analysis"]

   pprint(analysis)

These quantities are descriptive metadata. Binny does not
automatically apply analysis scale cuts, remove tomographic
bins or exclude correlation combinations.

Data provenance and CosmoSIS validation
---------------------------------------

The HSC Year 3 source distributions were independently
cross-validated against the HSC cosmic shear data distributed
through the
`CosmoSIS Standard Library
<https://github.com/joezuntz/cosmosis-standard-library>`_.

The comparison used the file

``likelihood/hsc_cosmic_shear/hsc_y3_fourier_shear.sacc``

from repository commit
``a51c641cbd028f6d71629bd4072d2d0f6c6901c7``.

All four source redshift grids and distribution arrays were
found to be numerically identical to those extracted from
the Zhang et al. tomographic data product.

The CosmoSIS product is an independent validation source,
rather than the primary extraction source.

The exact upstream repository commits, file names and
SHA-256 checksums are retained in the packaged provenance
metadata.

Acknowledgments and usage
-------------------------

Binny is an open-source scientific software project developed
for non-commercial research, education, reproducibility and
cosmological forecasting.

We gratefully acknowledge the HSC Collaboration, the Subaru
Telescope, the SDSS/BOSS collaborations, the authors of the
original cosmological analyses, and the CosmoSIS developers
and maintainers for making these scientific products and
software available.

Binny does not claim ownership or authorship of the original
scientific data.

Users should cite the original scientific publications and
include the acknowledgments appropriate to the corresponding
data releases.

The original data remain subject to their respective upstream
terms. Binny's software license applies separately to its
software and does not supersede those terms.

Explicit redistribution permission for the extracted numerical
products has not been independently established.

References
----------

* `HSC Year 1 cosmic shear
  <https://arxiv.org/abs/1906.06041>`_.
* `HSC Year 3 real-space cosmic shear
  <https://arxiv.org/abs/2304.00702>`_.
* `HSC Year 3 Fourier-space cosmic shear
  <https://arxiv.org/abs/2304.00701>`_.
* `HSC Year 3 tomographic 2x2pt analysis
  <https://arxiv.org/abs/2507.01377>`_.
* `HSC Year 3 tomographic 3x2pt analysis
  <https://arxiv.org/abs/2507.01386>`_.
* `HSC Year 3 official data release
  <https://hsc-release.mtk.nao.ac.jp/doc/index.php/s19a-shape-catalog-pdr3/>`_.
* `HSC Year 3 tomographic data-sharing repository
  <https://github.com/ztq1996/hscy3-data-sharing>`_.
* `CosmoSIS Standard Library
  <https://github.com/joezuntz/cosmosis-standard-library>`_.
