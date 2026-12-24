Euclid survey
=============

Binny provides analytical Euclid forecast configurations and
predefined redshift distributions from publicly available Euclid
simulation benchmarks.

The simulation-based presets are derived from data products associated
with Cosmology Likelihood for Observables in Euclid (CLOE),
``cloelib`` and ``cloelike``. For related Euclid galaxy mock
catalogue methodology, see :cite:t:`euclid2025_flagship`.

Available presets
-----------------

.. list-table:: Available Euclid galaxy samples.
   :header-rows: 1
   :class: binny-table compact-table

   * - Year
     - Role
     - Selection
     - Bins
     - Origin
   * - ``nominal``
     - Source
     - Photometric
     - 10
     - Analytical forecast
   * - ``nominal``
     - Lens
     - Spectroscopic
     - 4
     - Analytical forecast
   * - ``dr1_like``
     - Source
     - Photometric
     - 6
     - Simulation benchmark
   * - ``dr3_like``
     - Source
     - Photometric
     - 13
     - CLOE simulation
   * - ``dr3_like``
     - Lens
     - Photometric
     - 13
     - CLOE simulation

The ``dr1_like`` and ``dr3_like`` identifiers describe simulation
benchmark configurations, not observational Euclid data releases.

The 13-bin configuration uses the same photometric galaxy sample
for cosmic shear and photometric galaxy clustering, following the
CLOE baseline configuration.

The nominal spectroscopic lens sample is an analytical model of
the H-alpha galaxy population. It is not constructed from measured
Euclid spectroscopic redshifts.

.. dropdown:: Show Euclid YAML configuration
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/euclid_survey_specs.yaml
      :language: yaml


Loading a preset
----------------

The survey identifier is ``euclid``. The desired configuration is
selected using the ``year`` and ``role`` arguments.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       "euclid",
       year="dr3_like",
       role="source",
   )

   lens = build_survey_tomography(
       "euclid",
       year="nominal",
       role="lens",
   )


Tomographic redshift distributions
----------------------------------

Source tomography
~~~~~~~~~~~~~~~~~

The nominal configuration constructs tomographic distributions
from an analytical parent redshift distribution and a photometric
redshift assignment model.

The simulation benchmarks instead provide externally constructed
tomographic redshift distributions. Binny preserves their native
redshift grids and stored numerical values.

Each displayed tomographic distribution is normalized individually.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography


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
               label="Parent distribution",
               zorder=30,
           )

           ax.legend(
               frameon=True,
               fontsize=9,
               loc="upper right",
           )

       ax.axhline(
           0.0,
           color="k",
           linewidth=2.0,
           zorder=1000,
       )

       ax.set_title(f"{title}: {result.n_bins} bins")
       ax.set_xlabel("Redshift $z$")
       ax.set_ylim(bottom=0.0)


   years = ["nominal", "dr1_like", "dr3_like"]

   fig, axes = plt.subplots(
       len(years),
       1,
       figsize=(10.5, 10.5),
   )

   for ax, year in zip(axes, years, strict=True):
       result = build_survey_tomography(
           "euclid",
           year=year,
           role="source",
       )

       plot_bins(ax, result, f"Euclid {year}")
       ax.set_ylabel(r"Normalized $n_i(z)$")
       ax.set_xlim(0.0, result.z.max())

   plt.tight_layout()

.. dropdown:: Show source tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography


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
                  label="Parent distribution",
                  zorder=30,
              )

              ax.legend(
                  frameon=True,
                  fontsize=9,
                  loc="upper right",
              )

          ax.axhline(
              0.0,
              color="k",
              linewidth=2.0,
              zorder=1000,
          )

          ax.set_title(f"{title}: {result.n_bins} bins")
          ax.set_xlabel("Redshift $z$")
          ax.set_ylim(bottom=0.0)


      years = ["nominal", "dr1_like", "dr3_like"]

      fig, axes = plt.subplots(
          len(years),
          1,
          figsize=(10.5, 10.5),
      )

      for ax, year in zip(axes, years, strict=True):
          result = build_survey_tomography(
              "euclid",
              year=year,
              role="source",
          )

          plot_bins(ax, result, f"Euclid {year}")
          ax.set_ylabel(r"Normalized $n_i(z)$")
          ax.set_xlim(0.0, result.z.max())

      plt.tight_layout()

Lens tomography
~~~~~~~~~~~~~~~

The nominal spectroscopic and DR3-like photometric lens samples
represent different galaxy selections.

The nominal configuration uses four spectroscopic bins over
:math:`0.9 \leq z \leq 1.8`.
The DR3-like configuration uses the same 13 photometric bins as
the corresponding source sample.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography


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
               label="Parent distribution",
               zorder=30,
           )

           ax.legend(
               frameon=True,
               fontsize=9,
               loc="upper right",
           )

       ax.axhline(
           0.0,
           color="k",
           linewidth=2.0,
           zorder=1000,
       )

       ax.set_title(f"{title}: {result.n_bins} bins")
       ax.set_xlabel("Redshift $z$")
       ax.set_ylim(bottom=0.0)


   years = ["nominal", "dr3_like"]
   titles = ["Spectroscopic lenses", "Photometric lenses"]

   fig, axes = plt.subplots(
       1,
       len(years),
       figsize=(11.5, 4.8),
   )

   for ax, year, title in zip(
       axes, years, titles, strict=True
   ):
       result = build_survey_tomography(
           "euclid",
           year=year,
           role="lens",
       )

       plot_bins(ax, result, title)

   axes[0].set_xlim(0.75, 1.9)
   axes[1].set_xlim(0.0, 3.0)
   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plt.tight_layout()

.. dropdown:: Show lens tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography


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
                  label="Parent distribution",
                  zorder=30,
              )

              ax.legend(
                  frameon=True,
                  fontsize=9,
                  loc="upper right",
              )

          ax.axhline(
              0.0,
              color="k",
              linewidth=2.0,
              zorder=1000,
          )

          ax.set_title(f"{title}: {result.n_bins} bins")
          ax.set_xlabel("Redshift $z$")
          ax.set_ylim(bottom=0.0)


      years = ["nominal", "dr3_like"]
      titles = ["Spectroscopic lenses", "Photometric lenses"]

      fig, axes = plt.subplots(
          1,
          len(years),
          figsize=(11.5, 4.8),
      )

      for ax, year, title in zip(
          axes, years, titles, strict=True
      ):
          result = build_survey_tomography(
              "euclid",
              year=year,
              role="lens",
          )

          plot_bins(ax, result, title)

      axes[0].set_xlim(0.75, 1.9)
      axes[1].set_xlim(0.0, 3.0)
      axes[0].set_ylabel(r"Normalized $n_i(z)$")

      plt.tight_layout()

Custom tomographic binning
--------------------------

Custom source tomography
~~~~~~~~~~~~~~~~~~~~~~~~

The nominal analytical source population can be assigned to
alternative tomographic bins using the photometric redshift model.

For the DR3-like simulation benchmark, the parent distribution
can be reconstructed from the predefined distributions using
the published per-bin galaxy surface densities.

The reconstructed parent can then be subdivided in true redshift
using deterministic binning. This is not a reconstruction of
the original photometric selection or its assignment probabilities.

The following examples compare equidistant and equipopulated
binning. Individual bins are not independently normalized, so
their relative population fractions remain visible.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography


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
               label="Parent distribution",
               zorder=30,
           )

           ax.legend(
               frameon=True,
               fontsize=9,
               loc="upper right",
           )

       ax.axhline(
           0.0,
           color="k",
           linewidth=2.0,
           zorder=1000,
       )

       ax.set_title(f"{title}: {result.n_bins} bins")
       ax.set_xlabel("Redshift $z$")
       ax.set_ylim(bottom=0.0)


   years = ["nominal", "dr3_like"]
   schemes = ["equidistant", "equipopulated"]

   fig, axes = plt.subplots(
       len(years),
       len(schemes),
       figsize=(11.5, 8.5),
   )

   for row, year in enumerate(years):
       parent = build_survey_tomography(
           "euclid",
           year=year,
           role="source",
       )

       for col, scheme in enumerate(schemes):
           overrides = {
               "bins": {
                   "scheme": scheme,
                   "n_bins": 5,
                   "range": [
                       float(parent.z.min()),
                       float(parent.z.max()),
                   ],
               },
               "normalize_bins": False,
           }

           if year == "dr3_like":
               overrides["kind"] = "deterministic"

           result = build_survey_tomography(
               "euclid",
               year=year,
               role="source",
               overrides=overrides,
           )

           ax = axes[row, col]

           plot_bins(
               ax,
               result,
               f"{year}: {scheme.capitalize()}",
               show_parent=True,
           )

           ax.set_xlim(parent.z.min(), parent.z.max())

   for ax in axes[:, 0]:
       ax.set_ylabel(r"$n_i(z)$")

   plt.tight_layout()

.. dropdown:: Show custom source binning code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography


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
                  label="Parent distribution",
                  zorder=30,
              )

              ax.legend(
                  frameon=True,
                  fontsize=9,
                  loc="upper right",
              )

          ax.axhline(
              0.0,
              color="k",
              linewidth=2.0,
              zorder=1000,
          )

          ax.set_title(f"{title}: {result.n_bins} bins")
          ax.set_xlabel("Redshift $z$")
          ax.set_ylim(bottom=0.0)


      years = ["nominal", "dr3_like"]
      schemes = ["equidistant", "equipopulated"]

      fig, axes = plt.subplots(
          len(years),
          len(schemes),
          figsize=(11.5, 8.5),
      )

      for row, year in enumerate(years):
          parent = build_survey_tomography(
              "euclid",
              year=year,
              role="source",
          )

          for col, scheme in enumerate(schemes):
              overrides = {
                  "bins": {
                      "scheme": scheme,
                      "n_bins": 5,
                      "range": [
                          float(parent.z.min()),
                          float(parent.z.max()),
                      ],
                  },
                  "normalize_bins": False,
              }

              if year == "dr3_like":
                  overrides["kind"] = "deterministic"

              result = build_survey_tomography(
                  "euclid",
                  year=year,
                  role="source",
                  overrides=overrides,
              )

              ax = axes[row, col]

              plot_bins(
                  ax,
                  result,
                  f"{year}: {scheme.capitalize()}",
                  show_parent=True,
              )

              ax.set_xlim(parent.z.min(), parent.z.max())

      for ax in axes[:, 0]:
          ax.set_ylabel(r"$n_i(z)$")

      plt.tight_layout()

Supplying source population weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The DR1-like benchmark contains six externally supplied
tomographic distributions, but independently calibrated
population weights are not provided with this product.

The stored histogram amplitudes should not be interpreted as
physical galaxy number densities.

For population-weighted custom tomography, users may supply
their own population weights or an independent parent distribution.

The following example assumes equal population weights for
illustrative purposes only.

.. dropdown:: Show custom DR1-like source binning
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      from binny.surveys import build_survey_tomography

      reference = build_survey_tomography(
          "euclid",
          year="dr1_like",
          role="source",
      )

      weights = {
          i: 1.0 for i in reference.bins
      }

      result = build_survey_tomography(
          "euclid",
          year="dr1_like",
          role="source",
          overrides={
              "kind": "deterministic",
              "parent_bin_weights": weights,
              "bins": {
                  "scheme": "equipopulated",
                  "n_bins": 5,
              },
              "normalize_bins": False,
          },
      )

These assumed weights are not released Euclid calibration data.

Custom lens tomography
~~~~~~~~~~~~~~~~~~~~~~

The nominal spectroscopic lens distribution supports alternative
redshift boundaries using the existing spectroscopic assignment model.

The DR3-like photometric lens distribution supports custom
true-redshift binning using its population-weighted parent.

The published spectroscopic number densities, galaxy biases
and volumes correspond to the original reference boundaries.
They cannot automatically be assigned to newly constructed bins.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography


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
               label="Parent distribution",
               zorder=30,
           )

           ax.legend(
               frameon=True,
               fontsize=9,
               loc="upper right",
           )

       ax.axhline(
           0.0,
           color="k",
           linewidth=2.0,
           zorder=1000,
       )

       ax.set_title(f"{title}: {result.n_bins} bins")
       ax.set_xlabel("Redshift $z$")
       ax.set_ylim(bottom=0.0)


   years = ["nominal", "dr3_like"]
   schemes = ["equidistant", "equipopulated"]

   fig, axes = plt.subplots(
       len(years),
       len(schemes),
       figsize=(11.5, 8.5),
   )

   for row, year in enumerate(years):
       parent = build_survey_tomography(
           "euclid",
           year=year,
           role="lens",
       )

       if year == "nominal":
           z_min, z_max = parent.spec["bins"]["edges"][
               0
           ], parent.spec["bins"]["edges"][-1]
       else:
           z_min = float(parent.z.min())
           z_max = float(parent.z.max())

       for col, scheme in enumerate(schemes):
           overrides = {
               "bins": {
                   "scheme": scheme,
                   "n_bins": 4 if year == "nominal" else 5,
                   "range": [z_min, z_max],
               },
               "normalize_bins": False,
           }

           if year == "dr3_like":
               overrides["kind"] = "deterministic"

           result = build_survey_tomography(
               "euclid",
               year=year,
               role="lens",
               overrides=overrides,
           )

           ax = axes[row, col]

           plot_bins(
               ax,
               result,
               f"{year}: {scheme.capitalize()}",
               show_parent=True,
           )

           ax.set_xlim(z_min, z_max)

   for ax in axes[:, 0]:
       ax.set_ylabel(r"$n_i(z)$")

   plt.tight_layout()

.. dropdown:: Show custom lens binning code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography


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
                  label="Parent distribution",
                  zorder=30,
              )

              ax.legend(
                  frameon=True,
                  fontsize=9,
                  loc="upper right",
              )

          ax.axhline(
              0.0,
              color="k",
              linewidth=2.0,
              zorder=1000,
          )

          ax.set_title(f"{title}: {result.n_bins} bins")
          ax.set_xlabel("Redshift $z$")
          ax.set_ylim(bottom=0.0)


      years = ["nominal", "dr3_like"]
      schemes = ["equidistant", "equipopulated"]

      fig, axes = plt.subplots(
          len(years),
          len(schemes),
          figsize=(11.5, 8.5),
      )

      for row, year in enumerate(years):
          parent = build_survey_tomography(
              "euclid",
              year=year,
              role="lens",
          )

          if year == "nominal":
              z_min, z_max = parent.spec["bins"]["edges"][
                  0
              ], parent.spec["bins"]["edges"][-1]
          else:
              z_min = float(parent.z.min())
              z_max = float(parent.z.max())

          for col, scheme in enumerate(schemes):
              overrides = {
                  "bins": {
                      "scheme": scheme,
                      "n_bins": 4 if year == "nominal" else 5,
                      "range": [z_min, z_max],
                  },
                  "normalize_bins": False,
              }

              if year == "dr3_like":
                  overrides["kind"] = "deterministic"

              result = build_survey_tomography(
                  "euclid",
                  year=year,
                  role="lens",
                  overrides=overrides,
              )

              ax = axes[row, col]

              plot_bins(
                  ax,
                  result,
                  f"{year}: {scheme.capitalize()}",
                  show_parent=True,
              )

              ax.set_xlim(z_min, z_max)

      for ax in axes[:, 0]:
          ax.set_ylabel(r"$n_i(z)$")

      plt.tight_layout()

Survey properties
-----------------

Photometric galaxy populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Galaxy surface densities.
   :header-rows: 1
   :class: binny-table compact-table

   * - Configuration
     - Surface density (arcmin⁻²)
     - Origin
   * - Nominal source
     - 30.0
     - Analytical forecast
   * - DR1-like source
     - Not provided
     - Simulation benchmark
   * - DR3-like source
     - 24.27646
     - CLOE
   * - DR3-like lens
     - 24.27646
     - CLOE shared photometric sample

The DR3-like source and lens configurations describe the same
galaxy population. Their surface densities must therefore
not be added together.

The nominal forecast assumes a survey area of 15,000 square degrees.
This nominal area is not a measurement of an observational
Euclid release footprint.


Spectroscopic galaxy populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Nominal spectroscopic forecast parameters.
   :header-rows: 1
   :class: binny-table compact-table

   * - Redshift interval
     - Comoving density (:math:`h^3\,\mathrm{Mpc}^{-3}`)
     - Galaxy bias
   * - 0.9–1.1
     - :math:`6.86\times10^{-4}`
     - 1.46
   * - 1.1–1.3
     - :math:`5.58\times10^{-4}`
     - 1.61
   * - 1.3–1.5
     - :math:`4.21\times10^{-4}`
     - 1.75
   * - 1.5–1.8
     - :math:`2.61\times10^{-4}`
     - 1.90

The nominal spectroscopic redshift uncertainty follows

.. math::

   \sigma_z(z) = 0.001(1+z).

The original forecast population statistics can be accessed
through the survey analysis interface.

.. dropdown:: Show population statistics code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      from binny.surveys import (
          build_survey_tomography,
          survey_population_stats,
      )

      lens = build_survey_tomography(
          "euclid",
          role="lens",
          year="nominal",
          include_tomo_metadata=True,
      )

      population = survey_population_stats(lens)

      print(population["comoving_density_per_bin"])

These densities are supplied reference values rather than
quantities inferred from the analytical redshift distributions.

References
----------

* Euclid preparation: VII. Forecast validation for Euclid cosmological probes :cite:p:`euclid2020_forecasts`.
* CLOE: Theoretical recipe :cite:p:`euclid2026_cloe1`.
* CLOE: Code implementation :cite:p:`euclid2026_cloe2`.
* CLOE: Inference and forecasts :cite:p:`euclid2026_cloe3`.
* `CLOE repository
  <https://github.com/cloe-org/cloe>`_.
* `cloelib repository
  <https://github.com/cloe-org/cloelib>`_.
* `cloelike repository
  <https://github.com/cloe-org/cloelike>`_.

Data provenance and licensing
-----------------------------

The Euclid simulation benchmarks originate from public CLOE,
cloelib and cloelike research data products
:cite:p:`cloe_data2023,cloe_profiling2026`. The original data
are licensed under CC BY 4.0. These benchmarks are not
observational Euclid data releases.

* :download:`Detailed data provenance <../../../src/binny/surveys/data/euclid/README.md>`.
* :download:`Data licensing and redistribution <../../../src/binny/surveys/data/euclid/LICENSING.md>`.
