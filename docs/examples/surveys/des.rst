DES survey
==========

Binny provides calibrated tomographic redshift distributions from
the Dark Energy Survey (DES) Year 1 (Y1), Year 3 (Y3) and
Year 6 (Y6) cosmology data products.

The presets use the released lens and source distributions directly,
rather than approximating them with analytical redshift models.

Data provenance
---------------

The Y1 and Y3 data products are retrieved directly from the DES
public data server. The nominal Y6 cosmology data product is
retrieved from a pinned revision of the CosmoSIS standard library.

Only the extracted redshift distributions and their provenance
metadata are included in the local preset data directory.
The original Flexible Image Transport System (FITS) files,
covariance matrices and measured correlation functions are
not included.

* `DES Y1 data <https://desdr-server.ncsa.illinois.edu/despublic/y1a1_files/>`_
* `DES Y3 data <https://desdr-server.ncsa.illinois.edu/despublic/y3a2_files/>`_
* `DES Y6 key products <https://des.ncsa.illinois.edu/releases/y6a2/Y6key-products>`_
* `Y6 FITS download source <https://github.com/joezuntz/cosmosis-standard-library/blob/a51c641cbd028f6d71629bd4072d2d0f6c6901c7/likelihood/des-y6/3x2pt/3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits>`_
* `DES acknowledgments <https://des.ncsa.illinois.edu/thanks>`_
* `DES data access <https://www.darkenergysurvey.org/the-des-project/data-access/>`_

Data credit: DES Collaboration.

Users should consult the official DES release information for
data-use, citation, acknowledgment and redistribution conditions.
Redistribution permissions for the extracted tables have not
yet been independently verified.

Available samples
-----------------

.. list-table:: DES tomographic samples
   :header-rows: 1
   :widths: 15 30 15 25 15
   :class: binny-table compact-table

   * - Release
     - Lens sample
     - Lens bins
     - Source sample
     - Source bins
   * - Y1
     - redMaGiC
     - 5
     - Metacalibration
     - 4
   * - Y3
     - MagLim
     - 6
     - Metacalibration
     - 4
   * - Y6
     - MagLim++
     - 6
     - Metadetection
     - 4

All released tomographic distributions are retained.
Analysis-specific bin exclusions are distinct from the
available survey samples.

.. dropdown:: Show DES YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/des_survey_specs.yaml
      :language: yaml
      :caption: DES survey configuration

Loading a preset
----------------

The DES presets use predefined tomography and preserve the native
redshift grid of each released sample.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       "des",
       year="y6",
       role="source",
       include_tomo_metadata=True,
       include_survey_metadata=True,
   )

   z = source.z
   bins = source.bins

The same interface supports ``year="y1"``, ``year="y3"`` and
``year="y6"``, with either ``role="lens"`` or ``role="source"``.

Each individual distribution is normalized numerically:

.. math::

   \int n_i(z)\,\mathrm{d}z = 1.

The distributions describe calibrated true redshifts for galaxies
assigned to the corresponding tomographic selections.
No additional photometric redshift convolution is applied.

Downloading the original data
-----------------------------

The public downloader retrieves the original FITS products
and verifies their SHA-256 checksums.

.. code-block:: python

   from binny.surveys import download_des_data

   path = download_des_data(
       "y6",
       output_dir="data",
   )

All three products can also be downloaded from the command line:

.. code-block:: bash

   python -m binny.surveys.scripts.download_des \
       --release all --output-dir data

The nominal redshift distributions can be extracted using
the accompanying extraction script. This requires Astropy,
which is not needed for ordinary preset usage.

.. code-block:: bash

   python -m binny.surveys.scripts.extract_des_nz \
       data/y6/*.fits --output-dir data/y6

The extraction preserves the original redshift coordinates
and distribution values. Normalization is performed separately
when constructing the tomography.

Visualizing the redshift distributions
--------------------------------------

The following figure shows all 29 released DES tomographic
distributions across the three releases.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography

   years = ("y1", "y3", "y6")
   roles = ("lens", "source")

   fig, axes = plt.subplots(
       len(years),
       len(roles),
       figsize=(11.5, 10.5),
       squeeze=False,
   )

   for i, year in enumerate(years):
       for j, role in enumerate(roles):
           ax = axes[i, j]

           result = build_survey_tomography(
               "des",
               year=year,
               role=role,
           )

           colors = get_colors(result.n_bins)

           for (index, curve), color in zip(
               result.bins.items(), colors, strict=True
           ):
               ax.fill_between(
                   result.z,
                   0.0,
                   curve,
                   color=color,
                   alpha=0.65,
                   linewidth=0.0,
                   label=f"Bin {index + 1}",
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
               np.zeros_like(result.z),
               color="k",
               linewidth=2.0,
               zorder=1000,
           )

           sample = result.spec["sample_properties"]["sample"]

           ax.set_title(f"DES {year.upper()} {sample}")
           ax.set_xlabel("Redshift $z$")
           z_min, z_max = result.z[0], result.z[-1]
           padding = 0.05 * (z_max - z_min)
           ax.set_xlim(z_min - padding, z_max + padding)

           if j == 0:
               ax.set_ylabel(r"Normalized $n_i(z)$")

           legend = ax.legend(
               frameon=True,
               fontsize=9,
               loc="upper right",
               framealpha=1.0,
               facecolor="white",
           )
           legend.set_zorder(10000)

   fig.suptitle(
       "DES released tomographic redshift distributions",
       fontsize=16,
   )

   plt.tight_layout()

.. dropdown:: Show DES plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography

      years = ("y1", "y3", "y6")
      roles = ("lens", "source")

      fig, axes = plt.subplots(
          len(years),
          len(roles),
          figsize=(11.5, 10.5),
          squeeze=False,
      )

      for i, year in enumerate(years):
          for j, role in enumerate(roles):
              ax = axes[i, j]

              result = build_survey_tomography(
                  "des",
                  year=year,
                  role=role,
              )

              colors = get_colors(result.n_bins)

              for (index, curve), color in zip(
                  result.bins.items(), colors, strict=True
              ):
                  ax.fill_between(
                      result.z,
                      0.0,
                      curve,
                      color=color,
                      alpha=0.65,
                      linewidth=0.0,
                      label=f"Bin {index + 1}",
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
                  np.zeros_like(result.z),
                  color="k",
                  linewidth=2.0,
                  zorder=1000,
              )

              sample = result.spec["sample_properties"]["sample"]

              ax.set_title(f"DES {year.upper()} {sample}")
              ax.set_xlabel("Redshift $z$")
              z_min, z_max = result.z[0], result.z[-1]
              padding = 0.05 * (z_max - z_min)
              ax.set_xlim(z_min - padding, z_max + padding)

              if j == 0:
                  ax.set_ylabel(r"Normalized $n_i(z)$")

              legend = ax.legend(
                  frameon=True,
                  fontsize=9,
                  loc="upper right",
                  framealpha=1.0,
                  facecolor="white",
              )
              legend.set_zorder(10000)

      fig.suptitle(
          "DES released tomographic redshift distributions",
          fontsize=16,
      )

      plt.tight_layout()

Parent distributions
--------------------

The Y1 and Y3 FITS products provide per-bin ``NGAL`` values.
Binny uses these as relative weights when constructing the
parent redshift distribution:

.. math::

   n(z) =
   \frac{\sum_i w_i n_i(z)}{\sum_i w_i},

where each :math:`n_i(z)` has unit integral and :math:`w_i`
is the corresponding released ``NGAL`` value.

The precise density conventions associated with these FITS
headers have not yet been independently verified.
The weights should not be interpreted as actual galaxy counts.

The Y6 FITS product does not provide per-bin ``NGAL`` values.
For the Y6 lens sample, Binny instead uses the published galaxy
counts to construct a count-weighted parent distribution.
This reconstruction does not account for differences between raw
galaxy counts and sums of systematic weights.

For the Y6 source sample, the relative shear-response-weighted
population weights are not available. The default parent returned
by predefined tomography is therefore the sum of the original
released curves.

The Y3 source distributions contain a small number of negative
samples in the first tomographic bin. These are retained as
released, rather than silently clipped. Such signed curves
cannot directly be used as probability densities for sampling.

Source population weights and calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the Y6 source sample, the appropriate relative population
weight of tomographic bin :math:`i` is

.. math::

   W_i = \sum_{g \in i} w_g^{\mathrm{stat}} R_g,

where :math:`w_g^{\mathrm{stat}}` is the statistical shear
weight and :math:`R_g` is the shear response of galaxy :math:`g`.

These weights are not generally equivalent to raw galaxy counts
or effective number densities.

The Y3 and Y6 source redshift calibrations use bin
conditionalization in self-organizing map photometric redshift
calibration (SOMPZ). Calibration galaxies receive
tomographic-bin-dependent weights based on their recovery
through Balrog image injections.

Consequently, a population-weighted mixture of individually
calibrated tomographic distributions need not reproduce the
distribution obtained by directly calibrating the entire
non-tomographic sample.

See `Yin et al. <https://arxiv.org/abs/2510.23566>`_
for the Y6 source redshift calibration.

Neither the directly calibrated Y6 source parent distribution
nor the corresponding relative population weights are currently
included in Binny.

The exact systematic-weight sums for the Y6 lens bins remain unavailable.

Comparing parent distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following figure compares the reconstructed parent
distributions across the three DES releases.

All curves are normalized to unit integral for comparison.
The Y6 lens curve uses the published galaxy counts.
The Y6 source curve is shown as a dashed line and represents
a normalized sum of the released distributions rather than a
calibrated population-weighted parent distribution.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography
   from binny.utils.normalization import normalize_1d

   years = ("y1", "y3", "y6")
   roles = ("lens", "source")
   colors = get_colors(len(years))

   fig, axes = plt.subplots(
       1, len(roles),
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

.. dropdown:: Show parent distribution plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography
      from binny.utils.normalization import normalize_1d

      years = ("y1", "y3", "y6")
      roles = ("lens", "source")
      colors = get_colors(len(years))

      fig, axes = plt.subplots(
          1, len(roles),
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


Custom tomography
-----------------

Binny supports flexible tomographic binning of DES galaxy
populations using parent distributions reconstructed from the
released tomographic redshift distributions.

Users can choose the number of bins, binning scheme, explicit
bin boundaries and redshift uncertainty model independently
of the original DES tomographic configuration.

Deterministic binning
~~~~~~~~~~~~~~~~~~~~~

Deterministic binning assigns galaxies according to their true
redshifts, without introducing additional redshift uncertainties.

.. code-block:: python

   result = build_survey_tomography(
       "des",
       year="y3",
       role="source",
       overrides={
           "kind": "deterministic",
           "bins": {
               "scheme": "equipopulated",
               "n_bins": 5,
           },
       },
   )

The same interface supports equidistant bins and other supported
binning schemes. Explicit boundaries can instead be supplied
through ``bins.edges``.

Photometric binning
~~~~~~~~~~~~~~~~~~~

Photometric redshift binning is supported by supplying a
redshift uncertainty model. Binny computes the resulting
tomographic distributions by accounting for the probability
of galaxies being assigned to each photometric redshift bin.

.. code-block:: python

   result = build_survey_tomography(
       "des",
       year="y3",
       role="source",
       overrides={
           "kind": "photoz",
           "bins": {
               "scheme": "equidistant",
               "n_bins": 5,
           },
           "uncertainties": {
               "scatter_scale": 0.05,
               "mean_offset": 0.0,
           },
       },
   )

The redshift uncertainty parameters are user-configurable.
The scatter value used here demonstrates the interface and
does not represent an official DES calibration.

The following figure compares deterministic equidistant,
deterministic equipopulated and photometric equidistant selections.
The individual distributions retain their relative population
normalizations so that their contributions can be compared
directly with the parent distribution.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography

   examples = (
       ("Deterministic equidistant", "deterministic", "equidistant", {}),
       ("Deterministic equipopulated", "deterministic", "equipopulated", {}),
       (
           "Photometric equidistant",
           "photoz",
           "equidistant",
           {"scatter_scale": 0.05, "mean_offset": 0.0},
       ),
   )

   roles = ("lens", "source")

   fig, axes = plt.subplots(
       len(examples),
       len(roles),
       figsize=(11.5, 12.0),
       sharex="col",
       sharey="col",
       squeeze=False,
   )

   for i, role in enumerate(roles):
       for j, (title, kind, scheme, uncertainties) in enumerate(examples):
           ax = axes[j, i]

           result = build_survey_tomography(
               "des",
               year="y3",
               role=role,
               overrides={
                   "kind": kind,
                   "bins": {
                       "scheme": scheme,
                       "n_bins": 5,
                   },
                   "uncertainties": uncertainties,
                   "normalize_bins": False,
               },
           )

           colors = get_colors(result.n_bins)

           for (index, curve), color in zip(
               result.bins.items(), colors, strict=True
           ):
               ax.fill_between(
                   result.z,
                   0.0,
                   curve,
                   color=color,
                   alpha=0.65,
                   linewidth=0.0,
                   label=f"Bin {index + 1}",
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

           ax.plot(
               result.z,
               np.zeros_like(result.z),
               color="k",
               linewidth=2.0,
               zorder=1000,
           )
           ax.set_title(f"{role.capitalize()}: {title}")
           if j == len(examples) - 1:
               ax.set_xlabel("Redshift $z$")
           z_min, z_max = result.z[0], result.z[-1]
           padding = 0.05 * (z_max - z_min)
           ax.set_xlim(z_min - padding, z_max + padding)
           ax.set_ylim(bottom=0.0)

           if i == 0:
               ax.set_ylabel(r"$n_i(z)$")

           legend = ax.legend(
               loc="upper right",
               frameon=True,
               framealpha=1.0,
               facecolor="white",
               fontsize=9,
           )
           legend.set_zorder(10000)

   plt.tight_layout()

.. dropdown:: Show custom tomography plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography

      examples = (
          ("Deterministic equidistant", "deterministic", "equidistant", {}),
          ("Deterministic equipopulated", "deterministic", "equipopulated", {}),
          (
              "Photometric equidistant",
              "photoz",
              "equidistant",
              {"scatter_scale": 0.05, "mean_offset": 0.0},
          ),
      )

      roles = ("lens", "source")

      fig, axes = plt.subplots(
          len(examples),
          len(roles),
          figsize=(11.5, 12.0),
          sharex="col",
          sharey="col",
          squeeze=False,
      )

      for i, role in enumerate(roles):
          for j, (title, kind, scheme, uncertainties) in enumerate(examples):
              ax = axes[j, i]

              result = build_survey_tomography(
                  "des",
                  year="y3",
                  role=role,
                  overrides={
                      "kind": kind,
                      "bins": {
                          "scheme": scheme,
                          "n_bins": 5,
                      },
                      "uncertainties": uncertainties,
                      "normalize_bins": False,
                  },
              )

              colors = get_colors(result.n_bins)

              for (index, curve), color in zip(
                  result.bins.items(), colors, strict=True
              ):
                  ax.fill_between(
                      result.z,
                      0.0,
                      curve,
                      color=color,
                      alpha=0.65,
                      linewidth=0.0,
                      label=f"Bin {index + 1}",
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

              ax.plot(
                  result.z,
                  np.zeros_like(result.z),
                  color="k",
                  linewidth=2.0,
                  zorder=1000,
              )
              ax.set_title(f"{role.capitalize()}: {title}")
              if j == len(examples) - 1:
                  ax.set_xlabel("Redshift $z$")
              z_min, z_max = result.z[0], result.z[-1]
              padding = 0.05 * (z_max - z_min)
              ax.set_xlim(z_min - padding, z_max + padding)
              ax.set_ylim(bottom=0.0)

              if i == 0:
                  ax.set_ylabel(r"$n_i(z)$")

              legend = ax.legend(
                  loc="upper right",
                  frameon=True,
                  framealpha=1.0,
                  facecolor="white",
                  fontsize=9,
              )
              legend.set_zorder(10000)

      plt.tight_layout()


Population conservation
~~~~~~~~~~~~~~~~~~~~~~~

For deterministic bins covering the entire sampled redshift
range, the unnormalized bin distributions satisfy

.. math::

   \sum_i n_i(z) = n(z).

With photometric redshift uncertainties, galaxies may scatter
outside the requested observed-redshift interval. Consequently,
the selected population need not equal the full parent population.

Supplying population weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Custom binning of Y6 source distributions requires either explicit
population weights for the original released bins or an
explicit parent redshift model.

.. code-block:: python

   def build_custom_y6(weights):
       return build_survey_tomography(
           "des",
           year="y6",
           role="source",
           overrides={
               "kind": "deterministic",
               "parent_bin_weights": weights,
               "bins": {
                   "scheme": "equipopulated",
                   "n_bins": 5,
               },
           },
       )

The ``weights`` mapping must contain one non-negative weight
for every original released bin, using zero-based bin indices.
At least one weight must be positive.

These weights refer to the original released bins, not the
newly constructed bins. Their overall normalization is irrelevant.

User-supplied weights can also replace the default relative
``NGAL`` weights for Y1 and Y3.

The provenance of the reconstructed parent is retained in
the resolved tomography specification:

.. code-block:: python

   provenance = result.spec["sample_properties"]["parent_distribution"]

An explicit parent model may alternatively be supplied through
the ``nz`` override. Population weights and an explicit parent
model cannot be supplied simultaneously.

Survey metadata
---------------

The observational metadata and its provenance are available
from the tomography specification.

.. code-block:: python

   properties = source.spec["sample_properties"]

   print(properties["provenance"])
   print(properties["catalogue_properties"])
   print(properties["analysis_footprint"])

Number density and shape noise
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Effective number density and ellipticity dispersion depend
on the adopted convention.

The Y6 source catalogue properties follow
`Yamamoto et al. <https://arxiv.org/abs/2501.05665>`_,
Table 3 and equations (11)--(14).

.. list-table:: Effective source catalogue properties
   :header-rows: 1
   :class: binny-table compact-table

   * - Release
     - Convention
     - Effective density (arcmin\ :sup:`-2`)
     - Per-component ellipticity dispersion
   * - Y3
     - Chang et al. (2013)
     - 5.32
     - 0.255
   * - Y3
     - Heymans et al. (2012)
     - 5.59
     - 0.261
   * - Y6
     - Chang et al. (2013)
     - 7.97
     - 0.270
   * - Y6
     - Heymans et al. (2012)
     - 8.22
     - 0.289

The effective number density in the Heymans et al. convention
is calculated from galaxy weights:

.. math::

   n_{\mathrm{eff}} =
   \frac{(\sum_g w_g)^2}{A\sum_g w_g^2},

where :math:`A` is the catalogue area.

The density and ellipticity dispersion must be used consistently
within the same convention. For per-component ellipticity
dispersion, the corresponding white shape-noise contribution is

.. math::

   N_\ell = \frac{\sigma_e^2}{n_{\mathrm{eff}}},

with the effective density expressed per steradian.

The catalogue-level values do not determine individual
tomographic-bin densities.

Survey footprint
~~~~~~~~~~~~~~~~

The Y6 source shape catalogue covers 4422 square degrees.
The joint cosmology footprint covers 4031.04 square degrees,
as reported in
`Rodriguez-Monroy and Weaverdyck et al. <https://arxiv.org/abs/2509.07943>`_,
Section 3.4 and Table 2.

These areas describe different selections and must not
be used interchangeably.

Analysis choices
----------------

The released distributions do not themselves specify the
complete cosmological analysis configuration.

The fiducial Y6 analysis excludes the second lens bin,
but the Binny preset retains all six released lens bins.

Angular scale cuts, multipole ranges, galaxy bias,
intrinsic alignment prescriptions and nuisance parameter
priors are separate analysis choices.


Observational metadata and references
-------------------------------------

The observational properties included in the DES survey presets
are compiled from the published DES analyses and released FITS
data products. References are also recorded in the survey
configuration alongside the corresponding quantities.

DES Year 1
~~~~~~~~~~

* `Elvin-Poole et al. (2018) <https://arxiv.org/abs/1708.01536>`_:
  redMaGiC sample selection, survey footprint, tomographic
  boundaries and galaxy population statistics.
* `Troxel et al. (2018) <https://arxiv.org/abs/1708.01538>`_:
  source sample selection, effective number density and
  per-component shape noise.

DES Year 3
~~~~~~~~~~

* `Porredon et al. (2022) <https://arxiv.org/abs/2105.13546>`_:
  MagLim cosmology analysis, survey footprint and galaxy
  sample properties.
* `Giannini et al. (2024) <https://doi.org/10.1093/mnras/stad2945>`_:
  MagLim tomographic selection and per-bin population statistics.

DES Year 6
~~~~~~~~~~

* `Giannini et al. <https://arxiv.org/abs/2509.07964>`_:
  MagLim++ lens sample selection and redshift calibration.
* `Weaverdyck and Rodríguez-Monroy et al. <https://arxiv.org/abs/2601.14484>`_:
  lens galaxy population statistics used for the count-weighted
  parent reconstruction.
* `Rodríguez-Monroy and Weaverdyck et al. <https://arxiv.org/abs/2509.07943>`_:
  joint cosmology analysis footprint.
* `Yamamoto et al. <https://arxiv.org/abs/2501.05665>`_:
  source shape catalogue properties, effective number density
  and shape noise conventions, including the comparison with Y3.
* `Yin et al. <https://arxiv.org/abs/2510.23566>`_:
  source sample selection, population statistics, redshift
  calibration and shear-response weighting.

Derived quantities
~~~~~~~~~~~~~~~~~~

Sky fractions and raw angular number densities are calculated
from the corresponding survey areas and galaxy counts.
Effective number densities and shape noise values are retained
with their published definitions.

The released tomographic redshift distributions and available
FITS header quantities are extracted directly from the data
products rather than reconstructed from published figures
or rounded tabulated values.

Source ellipticity dispersion and effective number density
----------------------------------------------------------

The Dark Energy Survey (DES) source presets include published effective
galaxy number densities and ellipticity dispersions for weak-lensing
covariance calculations and forecasts.

The metadata distinguishes between:

* ``released_number_density``: original FITS ``NGAL`` values.
* ``released_ellipticity_dispersion``: original FITS ``SIG_E`` values.
* ``published_shape_statistics``: published sample-wide statistics.
* ``published_tomographic_statistics``: published tomographic statistics.
* ``catalogue_properties``: full shape catalogue statistics, where available.

The original FITS values are preserved at their released numerical
precision. Published statistics are stored separately because the
sample selection, weighting and statistical definitions may differ.

For a per-component ellipticity dispersion, the angular shear
shape-noise power spectrum is

.. math::

   N_\ell^{ij} =
   \delta_{ij}\frac{\sigma_{e,i}^{2}}{n_{\mathrm{eff},i}},

where the effective number density is expressed in galaxies per
steradian.

The effective number density and ellipticity dispersion must be taken
from compatible statistical conventions. In particular, the Heymans
et al. (2012) and Chang et al. (2013) definitions should not be mixed.

The published total effective number density is not necessarily the
sum of the tomographic effective number densities. Similarly, the
total ellipticity dispersion is not the arithmetic mean of the
tomographic dispersions.

Effective number densities should not be interpreted as raw galaxy
counts or exact population weights.

The DES Y6 tomographic statistics refer to the cosmology sample,
whereas ``catalogue_properties`` describes the full Metadetection
shape catalogue.

The statistical definitions of the original FITS header quantities
remain unverified.
