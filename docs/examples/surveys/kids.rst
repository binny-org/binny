KiDS
====


Binny provides the calibrated source galaxy redshift distributions
from five publicly released KiDS cosmic shear analyses.

The original redshift distributions are extracted from the official
KiDS data products. The full cosmology data vectors, covariance
matrices and FITS products are not distributed with Binny.

The original numerical values are preserved in the extracted tables.
Normalization and custom tomographic binning are performed by Binny.

.. list-table:: Available KiDS source galaxy samples.
   :header-rows: 1
   :widths: 24 17 12 8 14 25
   :class: binny-table compact-table

   * - Release
     - Identifier
     - Calibration
     - Bins
     - Area (deg²)
     - Reference
   * - KiDS-450
     - ``450``
     - DIR
     - 4
     - 360.3
     - `Hildebrandt et al. <https://arxiv.org/abs/1606.05338>`__
   * - KiDS+VIKING-450
     - ``kv450``
     - DIR
     - 5
     - 341.3
     - `Hildebrandt et al. <https://arxiv.org/abs/1812.06076>`__
   * - KiDS-1000
     - ``1000``
     - SOM
     - 5
     - 777.4
     - `Hildebrandt et al. <https://arxiv.org/abs/2007.15635>`__
   * - KiDS-1000 vdB22
     - ``1000_vdb22``
     - SOM
     - 5
     - —
     - `van den Busch et al. <https://arxiv.org/abs/2204.02396>`_
   * - KiDS-Legacy
     - ``legacy``
     - SOM
     - 6
     - 967.4
     - `KiDS-Legacy <https://arxiv.org/abs/2503.19441>`_

These presets describe the source samples of the released cosmic
shear analyses.

Redshift calibration
--------------------

The Kilo-Degree Survey (KiDS) combines optical photometry with
near-infrared observations from the VISTA Kilo-Degree Infrared
Galaxy Survey (VIKING), where VISTA stands for Visible and
Infrared Survey Telescope for Astronomy.

The released redshift distributions included in Binny use
two principal calibration approaches.

.. list-table:: Redshift calibration methods.
   :header-rows: 1
   :widths: 15 30 55
   :class: binny-table compact-table

   * - Method
     - Definition
     - Description
   * - DIR
     - Weighted direct calibration
     - Spectroscopic reference galaxies are reweighted in
       photometric magnitude space to represent the target
       source galaxy sample.
   * - SOM
     - Self-organising map
     - Galaxies are grouped in photometric space using
       unsupervised learning. Reference redshifts are used
       to calibrate the corresponding galaxy populations.

The DIR methodology is described in
`Hildebrandt et al. <https://arxiv.org/abs/1606.05338>`__.

The SOM calibration methodology is described in
`Wright et al. <https://arxiv.org/abs/1909.09632>`_
and its application to KiDS-1000 in
`Hildebrandt et al. <https://arxiv.org/abs/2007.15635>`__.

The ``1000_vdb22`` preset represents the enhanced KiDS-1000
redshift calibration of
`van den Busch et al. (2022) <https://arxiv.org/abs/2204.02396>`_,
which extends the reference sample and improves its coverage
of the source photometric population.

These calibration methods describe how the released redshift
distributions were obtained. Binny uses the calibrated
distributions directly and does not rerun the original
redshift calibration pipelines.

.. dropdown:: Show KiDS YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/kids_survey_specs.yaml
      :language: yaml

Data access and reproducibility
-------------------------------


The original public data products are available from the
`KiDS science data releases
<https://kids.strw.leidenuniv.nl/sciencedata.php>`_.

The archives can also be downloaded directly through Binny:

.. code-block:: python

   from binny.surveys import download_kids_data

   path = download_kids_data(
       "legacy",
       output_dir="data/kids",
   )

Existing downloads are verified against their recorded SHA-256
checksums.

Binny provides command-line tools for downloading the original
archives, extracting the redshift distributions and regenerating
the survey configuration.

.. code-block:: bash

   python -m binny.surveys.scripts.download_kids --release all

The original archive names, archive checksums, selected archive
members and calibration methods are recorded in the distributed
metadata.

The original KiDS data products are licensed under the
`Creative Commons Attribution 4.0 International license
<https://creativecommons.org/licenses/by/4.0/>`_ (CC BY 4.0).

Redistribution of the extracted redshift distributions is permitted
under the conditions specified in the official
`KiDS acknowledgments policy
<https://kids.strw.leidenuniv.nl/acknowledgements.php>`_.

Users should cite the corresponding scientific publications and
include the acknowledgment appropriate to the original release.

The MIT software license of Binny applies separately to the software.

Available presets
-----------------


.. code-block:: python

   from binny.surveys import list_survey_presets

   presets = list_survey_presets("kids")
   print(presets)

Loading the released tomography
-------------------------------


The predefined tomographic distributions can be loaded directly
without specifying a parametric redshift distribution or a
photometric redshift uncertainty model.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       "kids",
       year="legacy",
       role="source",
       include_tomo_metadata=True,
       include_survey_metadata=True,
   )

   z = result.z
   nz = result.nz
   bins = result.bins

Each tomographic curve is normalized independently by default.

Released tomographic redshift distributions
-------------------------------------------

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.surveys import build_survey_tomography
   from binny.utils.normalization import normalize_1d
   from binny.style import get_colors

   releases = {
       "450": "KiDS-450",
       "kv450": "KiDS+VIKING-450",
       "1000": "KiDS-1000",
       "1000_vdb22": "KiDS-1000 vdB22",
       "legacy": "KiDS-Legacy",
   }


   def load_sample(year, **kwargs):
       return build_survey_tomography(
           "kids",
           year=year,
           role="source",
           include_tomo_metadata=True,
           **kwargs,
       )


   def plot_bins(ax, result, title, show_parent=False):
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

       if show_parent:
           ax.plot(
               result.z,
               result.nz,
               color="k",
               linestyle="--",
               linewidth=1.5,
               label=r"$n(z)$",
               zorder=30,
           )

       ax.plot(
           result.z,
           np.zeros_like(result.z),
           color="k",
           linewidth=2.0,
           zorder=1000,
       )


       ax.set_xlim(0.0, 3.5)
       ax.set_ylim(bottom=0.0)
       ax.set_xlabel(r"$z$")
       ax.set_ylabel(r"$n_i(z)$")
       ax.set_title(title)

       legend = ax.legend(
           loc="upper right",
           fontsize=9,
           frameon=True,
           framealpha=1.0,
           facecolor="white",
       )
       legend.set_zorder(10000)


   fig, axes = plt.subplots(
       3, 2, figsize=(11.5, 10.5),
   )

   for ax, (year, label) in zip(
       axes.flat, releases.items()
   ):
       result = load_sample(year)
       plot_bins(ax, result, label)

   axes.flat[-1].set_visible(False)

   fig.tight_layout()
   plt.show()

.. dropdown:: Python code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.surveys import build_survey_tomography
      from binny.utils.normalization import normalize_1d
      from binny.style import get_colors

      releases = {
          "450": "KiDS-450",
          "kv450": "KiDS+VIKING-450",
          "1000": "KiDS-1000",
          "1000_vdb22": "KiDS-1000 vdB22",
          "legacy": "KiDS-Legacy",
      }


      def load_sample(year, **kwargs):
          return build_survey_tomography(
              "kids",
              year=year,
              role="source",
              include_tomo_metadata=True,
              **kwargs,
          )


      def plot_bins(ax, result, title, show_parent=False):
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

          if show_parent:
              ax.plot(
                  result.z,
                  result.nz,
                  color="k",
                  linestyle="--",
                  linewidth=1.5,
                  label=r"$n(z)$",
                  zorder=30,
              )

          ax.plot(
              result.z,
              np.zeros_like(result.z),
              color="k",
              linewidth=2.0,
              zorder=1000,
          )


          ax.set_xlim(0.0, 3.5)
          ax.set_ylim(bottom=0.0)
          ax.set_xlabel(r"$z$")
          ax.set_ylabel(r"$n_i(z)$")
          ax.set_title(title)

          legend = ax.legend(
              loc="upper right",
              fontsize=9,
              frameon=True,
              framealpha=1.0,
              facecolor="white",
          )
          legend.set_zorder(10000)


      fig, axes = plt.subplots(
          3, 2, figsize=(11.5, 10.5),
      )

      for ax, (year, label) in zip(
          axes.flat, releases.items()
      ):
          result = load_sample(year)
          plot_bins(ax, result, label)

      axes.flat[-1].set_visible(False)

      fig.tight_layout()
      plt.show()

The released KiDS redshift distributions extend beyond the
photometric selection boundaries, with some releases tabulated
up to approximately :math:`z=6`.

Binny preserves the full released redshift grid, including its
high-redshift tails. Plotting limits do not modify the underlying
distributions or their normalization.

Parent redshift distributions
-----------------------------


A reconstructed parent distribution can be formed from the
individual released tomographic distributions:

.. math::

   n(z) =
   \frac{\sum_i w_i n_i(z)}{\sum_i w_i},

where the individual :math:`n_i(z)` distributions are normalized
and :math:`w_i` denotes the relative population weight of bin
:math:`i`.

The appropriate weights depend on the population being described.

For weak-lensing source samples, raw galaxy counts, statistical
weight sums and effective number densities are not generally
interchangeable.

The default parent distributions returned by Binny should therefore
be interpreted according to their recorded metadata. A sum of
released tomographic distributions is not necessarily equivalent
to a separately calibrated non-tomographic source distribution.

The following figure normalizes each reconstructed curve to unit
integral to compare its redshift dependence.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.surveys import build_survey_tomography
   from binny.utils.normalization import normalize_1d
   from binny.style import get_colors

   releases = {
       "450": "KiDS-450",
       "kv450": "KiDS+VIKING-450",
       "1000": "KiDS-1000",
       "1000_vdb22": "KiDS-1000 vdB22",
       "legacy": "KiDS-Legacy",
   }


   def load_sample(year, **kwargs):
       return build_survey_tomography(
           "kids",
           year=year,
           role="source",
           include_tomo_metadata=True,
           **kwargs,
       )


   def plot_bins(ax, result, title, show_parent=False):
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

       if show_parent:
           ax.plot(
               result.z,
               result.nz,
               color="k",
               linestyle="--",
               linewidth=1.5,
               label=r"$n(z)$",
               zorder=30,
           )

       ax.plot(
           result.z,
           np.zeros_like(result.z),
           color="k",
           linewidth=2.0,
           zorder=1000,
       )


       ax.set_xlim(0.0, 3.5)
       ax.set_ylim(bottom=0.0)
       ax.set_xlabel(r"$z$")
       ax.set_ylabel(r"$n_i(z)$")
       ax.set_title(title)

       legend = ax.legend(
           loc="upper right",
           fontsize=9,
           frameon=True,
           framealpha=1.0,
           facecolor="white",
       )
       legend.set_zorder(10000)


   fig, ax = plt.subplots(figsize=(9, 5))

   colors = get_colors(len(releases))

   for (year, label), color in zip(
       releases.items(), colors, strict=True
   ):
       result = load_sample(year)
       parent = normalize_1d(result.z, result.nz)

       definition = (
           "sum proxy"
           if year in {"450", "kv450"}
           else "NGAL-weighted proxy"
       )

       ax.plot(
           result.z,
           parent,
           color=color,
           linewidth=2.0,
           label=f"{label} ({definition})",
       )

   ax.axhline(0.0, color="k", linewidth=2.0)
   ax.set_xlim(0.0, 3.5)
   ax.set_xlabel(r"$z$")
   ax.set_ylabel(r"$n(z)$")
   ax.set_ylim(bottom=0.0)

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

.. dropdown:: Python code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.surveys import build_survey_tomography
      from binny.utils.normalization import normalize_1d
      from binny.style import get_colors

      releases = {
          "450": "KiDS-450",
          "kv450": "KiDS+VIKING-450",
          "1000": "KiDS-1000",
          "1000_vdb22": "KiDS-1000 vdB22",
          "legacy": "KiDS-Legacy",
      }


      def load_sample(year, **kwargs):
          return build_survey_tomography(
              "kids",
              year=year,
              role="source",
              include_tomo_metadata=True,
              **kwargs,
          )


      def plot_bins(ax, result, title, show_parent=False):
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

          if show_parent:
              ax.plot(
                  result.z,
                  result.nz,
                  color="k",
                  linestyle="--",
                  linewidth=1.5,
                  label=r"$n(z)$",
                  zorder=30,
              )

          ax.plot(
              result.z,
              np.zeros_like(result.z),
              color="k",
              linewidth=2.0,
              zorder=1000,
          )


          ax.set_xlim(0.0, 3.5)
          ax.set_ylim(bottom=0.0)
          ax.set_xlabel(r"$z$")
          ax.set_ylabel(r"$n_i(z)$")
          ax.set_title(title)

          legend = ax.legend(
              loc="upper right",
              fontsize=9,
              frameon=True,
              framealpha=1.0,
              facecolor="white",
          )
          legend.set_zorder(10000)


      fig, ax = plt.subplots(figsize=(9, 5))

      colors = get_colors(len(releases))

      for (year, label), color in zip(
          releases.items(), colors, strict=True
      ):
          result = load_sample(year)
          parent = normalize_1d(result.z, result.nz)

          definition = (
              "sum proxy"
              if year in {"450", "kv450"}
              else "NGAL-weighted proxy"
          )

          ax.plot(
              result.z,
              parent,
              color=color,
              linewidth=2.0,
              label=f"{label} ({definition})",
          )

      ax.axhline(0.0, color="k", linewidth=2.0)
      ax.set_xlim(0.0, 3.5)
      ax.set_xlabel(r"$z$")
      ax.set_ylabel(r"$n(z)$")
      ax.set_ylim(bottom=0.0)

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

Custom tomographic binning
--------------------------


The released distributions can also be used as inputs to Binny's
tomographic binning algorithms.

Users may change the number of bins, construct equidistant or
equipopulated boundaries, supply explicit boundaries, or provide
their own redshift assignment model.

For deterministic assignment, the boundaries operate directly in
true-redshift space. They do not reproduce the original KiDS
photometric sample selection.

The following example uses the KiDS-Legacy reconstructed parent
distribution to create eight equipopulated bins.

.. code-block:: python

   result = build_survey_tomography(
       "kids",
       year="legacy",
       role="source",
       overrides={
           "kind": "deterministic",
           "bins": {
               "scheme": "equal_number",
               "range": [0.025, 3.5],
               "n_bins": 8,
           },
           "normalize_bins": False,
       },
   )

With ``normalize_bins=False``, the tomographic curves retain
their relative population contributions.

Equidistant and equipopulated tomography
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.surveys import build_survey_tomography
   from binny.utils.normalization import normalize_1d
   from binny.style import get_colors

   releases = {
       "450": "KiDS-450",
       "kv450": "KiDS+VIKING-450",
       "1000": "KiDS-1000",
       "1000_vdb22": "KiDS-1000 vdB22",
       "legacy": "KiDS-Legacy",
   }


   def load_sample(year, **kwargs):
       return build_survey_tomography(
           "kids",
           year=year,
           role="source",
           include_tomo_metadata=True,
           **kwargs,
       )


   def plot_bins(ax, result, title, show_parent=False):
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

       if show_parent:
           ax.plot(
               result.z,
               result.nz,
               color="k",
               linestyle="--",
               linewidth=1.5,
               label=r"$n(z)$",
               zorder=30,
           )

       ax.plot(
           result.z,
           np.zeros_like(result.z),
           color="k",
           linewidth=2.0,
           zorder=1000,
       )


       ax.set_xlim(0.0, 3.5)
       ax.set_ylim(bottom=0.0)
       ax.set_xlabel(r"$z$")
       ax.set_ylabel(r"$n_i(z)$")
       ax.set_title(title)

       legend = ax.legend(
           loc="upper right",
           fontsize=9,
           frameon=True,
           framealpha=1.0,
           facecolor="white",
       )
       legend.set_zorder(10000)


   schemes = {
       "equidistant": "Equidistant",
       "equal_number": "Equipopulated",
   }

   fig, axes = plt.subplots(
       3, 2, figsize=(11.5, 10.5),
   )

   years = ("1000", "1000_vdb22", "legacy")

   for row, year in enumerate(years):
       for col, (scheme, label) in enumerate(schemes.items()):
           result = load_sample(
               year,
               overrides={
                   "kind": "deterministic",
                   "bins": {
                       "scheme": scheme,
                       "range": [0.025, 3.5],
                       "n_bins": 5,
                   },
                   "normalize_bins": False,
               },
           )

           plot_bins(
               axes[row, col],
               result,
               f"{releases[year]}: {label}",
               show_parent=True,
           )

   fig.tight_layout()
   plt.show()

.. dropdown:: Python code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.surveys import build_survey_tomography
      from binny.utils.normalization import normalize_1d
      from binny.style import get_colors

      releases = {
          "450": "KiDS-450",
          "kv450": "KiDS+VIKING-450",
          "1000": "KiDS-1000",
          "1000_vdb22": "KiDS-1000 vdB22",
          "legacy": "KiDS-Legacy",
      }


      def load_sample(year, **kwargs):
          return build_survey_tomography(
              "kids",
              year=year,
              role="source",
              include_tomo_metadata=True,
              **kwargs,
          )


      def plot_bins(ax, result, title, show_parent=False):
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

          if show_parent:
              ax.plot(
                  result.z,
                  result.nz,
                  color="k",
                  linestyle="--",
                  linewidth=1.5,
                  label=r"$n(z)$",
                  zorder=30,
              )

          ax.plot(
              result.z,
              np.zeros_like(result.z),
              color="k",
              linewidth=2.0,
              zorder=1000,
          )


          ax.set_xlim(0.0, 3.5)
          ax.set_ylim(bottom=0.0)
          ax.set_xlabel(r"$z$")
          ax.set_ylabel(r"$n_i(z)$")
          ax.set_title(title)

          legend = ax.legend(
              loc="upper right",
              fontsize=9,
              frameon=True,
              framealpha=1.0,
              facecolor="white",
          )
          legend.set_zorder(10000)


      schemes = {
          "equidistant": "Equidistant",
          "equal_number": "Equipopulated",
      }

      fig, axes = plt.subplots(
          3, 2, figsize=(11.5, 10.5),
      )

      years = ("1000", "1000_vdb22", "legacy")

      for row, year in enumerate(years):
          for col, (scheme, label) in enumerate(schemes.items()):
              result = load_sample(
                  year,
                  overrides={
                      "kind": "deterministic",
                      "bins": {
                          "scheme": scheme,
                          "range": [0.025, 3.5],
                          "n_bins": 5,
                      },
                      "normalize_bins": False,
                  },
              )

              plot_bins(
                  axes[row, col],
                  result,
                  f"{releases[year]}: {label}",
                  show_parent=True,
              )

      fig.tight_layout()
      plt.show()

Supplying population weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~


A user-supplied set of population weights can replace the default
weights when reconstructing the parent distribution.

This also enables custom binning of releases for which suitable
population weights are not supplied by default.

.. code-block:: python

   def custom_kids(year, weights, n_bins=5):
       return build_survey_tomography(
           "kids",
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

The weight mapping uses the zero-based indices of the original
released tomographic bins, not the newly constructed bins.

Alternatively, an explicitly supplied parent redshift distribution
can be used through the ``nz`` override.

Survey properties
-----------------


The survey configurations retain observational and calibration
metadata where these are available from the released data products
or corresponding publications.

.. code-block:: python

   from pprint import pprint

   result = build_survey_tomography(
       "kids",
       year="legacy",
       role="source",
       include_survey_metadata=True,
   )

   pprint(result.spec["sample_properties"])

The metadata includes the available survey footprint, sky fraction,
galaxy population information, selection boundaries, redshift
calibration method, number densities, ellipticity dispersions
and scientific references.

The effective survey sky fraction is defined as

.. math::

   f_{\mathrm{sky}} =
   \frac{A_{\mathrm{survey}}}{4\pi(180/\pi)^2},

where the survey area is expressed in square degrees.

Effective number density and ellipticity dispersion
---------------------------------------------------


The KiDS source presets contain per-bin ellipticity dispersions
for all five releases.

Published shape statistics and original FITS header values are
stored separately, following the same convention as the DES
presets.

.. list-table:: Tomographic ellipticity dispersions.
   :header-rows: 1
   :widths: 24 36 40
   :class: binny-table compact-table

   * - Release
     - Published dispersion
     - Released FITS dispersion
   * - KiDS-450
     - 0.293, 0.287, 0.279, 0.288
     - —
   * - KiDS+VIKING-450
     - 0.276, 0.269, 0.290, 0.281, 0.294
     - —
   * - KiDS-1000
     - 0.270, 0.258, 0.273, 0.254, 0.270
     - 0.26962, 0.25788, 0.27259, 0.25394, 0.27027
   * - KiDS-1000 vdB22
     - —
     - 0.27154, 0.26130, 0.27405, 0.25724, 0.27041
   * - KiDS-Legacy
     - 0.280, 0.270, 0.290, 0.260, 0.280, 0.300
     - 0.27717, 0.27156, 0.28991, 0.26186, 0.28017, 0.30018

The values in each row follow the original tomographic bin
ordering. Numerical values are rounded for presentation only;
the original precision is retained in the survey configuration.

FITS stands for Flexible Image Transport System. The ``SIG_E``
header quantities contain the released ellipticity dispersions,
while ``NGAL`` contains the released galaxy-density quantities.
Their precise statistical definitions depend on the original
data product.

The quantities can be accessed directly from the preset metadata.

.. code-block:: python

   properties = result.spec["sample_properties"]

   published = properties.get("published_shape_statistics", {})
   released = properties.get("released_ellipticity_dispersion", {})

   sigma_e_published = (
       published.get("ellipticity_dispersion", {}).get("per_bin")
   )

   sigma_e_released = released.get("per_bin")

   print(sigma_e_published)
   print(sigma_e_released)

For a per-component ellipticity dispersion, the angular
shape-noise power spectrum is

.. math::

   N_\ell^{ij} =
   \delta_{ij}
   \frac{\sigma_{e,i}^2}{n_{\mathrm{eff},i}},

where :math:`n_{\mathrm{eff},i}` is the effective galaxy number density
expressed in galaxies per steradian.

Published angular number densities expressed in galaxies per square
arcminute can be converted using

.. math::

   n_{\mathrm{eff},i}^{\mathrm{sr}^{-1}}
   =
   n_{\mathrm{eff},i}^{\mathrm{arcmin}^{-2}}
   \left(\frac{180 \times 60}{\pi}\right)^2.

The ellipticity dispersion and effective number density must
describe compatible statistical conventions and galaxy samples.

The original FITS ``NGAL`` and ``SIG_E`` quantities are retained at
their released precision. Their interpretation should follow the
corresponding data product conventions.

References
----------


* `KiDS-450 <https://arxiv.org/abs/1606.05338>`_.
* `KiDS+VIKING-450 <https://arxiv.org/abs/1812.06076>`_.
* `KiDS-1000 <https://arxiv.org/abs/2007.15635>`_.
* `KiDS-1000 vdB22 <https://arxiv.org/abs/2204.02396>`_.
* `KiDS-Legacy redshift calibration
  <https://arxiv.org/abs/2503.19440>`_.
* `KiDS-Legacy cosmic shear
  <https://arxiv.org/abs/2503.19441>`_.
* `Official KiDS science data releases
  <https://kids.strw.leidenuniv.nl/sciencedata.php>`_.

Users should cite the corresponding scientific publications and
include the acknowledgments required by the original data releases.
