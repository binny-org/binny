LSST survey
===========

Binny provides analytical LSST forecast configurations for lens
and source galaxy samples in Year 1 and Year 10, together with
a catalogue-derived source population from Data Preview 2 (DP2).

The analytical configurations are based on the DESC Science
Requirements Document :cite:p:`desc_srd` and are intended for
forecasting rather than representing calibrated observational
redshift distributions.

Available presets
-----------------

.. list-table:: Available LSST galaxy samples
   :header-rows: 1
   :class: binny-table compact-table

   * - Configuration
     - Role
     - Origin
   * - Year 1
     - Lens and source
     - Analytical forecast
   * - Year 10
     - Lens and source
     - Analytical forecast
   * - ``dp2_r24p5``
     - Source
     - Catalogue-derived parent distribution

.. dropdown:: Show LSST YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/lsst_survey_specs.yaml
      :language: yaml
      :caption: LSST survey configuration


Loading a preset
----------------

The analytical presets are selected using the survey year and role.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       "lsst",
       year="1",
       role="source",
   )

The catalogue-derived DP2 population is selected separately:

.. code-block:: python

   source_dp2 = build_survey_tomography(
       "lsst",
       sample="dp2_r24p5",
       role="source",
   )

Tomographic redshift distributions
----------------------------------

The figure below loads the LSST preset directly through Binny, constructs
the corresponding tomographic bins, and plots the resulting redshift
distributions for lens and source samples in years 1 and 10.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography


   def plot_bins(ax, result, title):
       z = result.z
       bin_dict = result.bins
       keys = sorted(bin_dict.keys())

       colors = get_colors(len(keys))

       for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
           curve = np.asarray(bin_dict[key], dtype=float)

           ax.fill_between(
               z,
               0.0,
               curve,
               color=color,
               alpha=0.65,
               linewidth=0.0,
               zorder=10 + i,
           )

           ax.plot(
               z,
               curve,
               color="k",
               linewidth=1.8,
               zorder=20 + i,
           )

       ax.plot(z, np.zeros_like(z), color="k", linewidth=2.0, zorder=1000)

       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")


   results = {}

   for role in ["lens", "source"]:
       for year in ["1", "10"]:
           results[(role, year)] = build_survey_tomography(
               "lsst",
               role=role,
               year=year,
               include_tomo_metadata=True,
           )


   fig, axes = plt.subplots(
       2,
       2,
       figsize=(11.5, 8.0),
   )

   panel_order = [
       (("lens", "1"), "Lens bins Y1"),
       (("source", "1"), "Source bins Y1"),
       (("lens", "10"), "Lens bins Y10"),
       (("source", "10"), "Source bins Y10"),
   ]

   for ax, (key, title) in zip(axes.ravel(), panel_order, strict=True):
       plot_bins(ax, results[key], title)

       role, year = key
       if role == "lens":
           ax.set_xlim(0.0, 1.5)

   axes[0, 0].set_ylabel(r"Normalized $n_i(z)$")
   axes[1, 0].set_ylabel(r"Normalized $n_i(z)$")

   plt.suptitle("LSST survey preset tomography", fontsize=16)

   plt.tight_layout(rect=(0, 0, 1, 0.97))

.. dropdown:: Show LSST plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography


      def plot_bins(ax, result, title):
          z = result.z
          bin_dict = result.bins
          keys = sorted(bin_dict.keys())

          colors = get_colors(len(keys))

          for i, (color, key) in enumerate(zip(colors, keys, strict=True)):
              curve = np.asarray(bin_dict[key], dtype=float)

              ax.fill_between(
                  z,
                  0.0,
                  curve,
                  color=color,
                  alpha=0.65,
                  linewidth=0.0,
                  zorder=10 + i,
              )

              ax.plot(
                  z,
                  curve,
                  color="k",
                  linewidth=1.8,
                  zorder=20 + i,
              )

          ax.plot(z, np.zeros_like(z), color="k", linewidth=2.0, zorder=1000)

          ax.set_title(title)
          ax.set_xlabel("Redshift $z$")


      results = {}

      for role in ["lens", "source"]:
          for year in ["1", "10"]:
              results[(role, year)] = build_survey_tomography(
                  "lsst",
                  role=role,
                  year=year,
                  include_tomo_metadata=True,
              )


      fig, axes = plt.subplots(
          2,
          2,
          figsize=(11.5, 8.0),
      )

      panel_order = [
          (("lens", "1"), "Lens bins Y1"),
          (("source", "1"), "Source bins Y1"),
          (("lens", "10"), "Lens bins Y10"),
          (("source", "10"), "Source bins Y10"),
      ]

      for ax, (key, title) in zip(axes.ravel(), panel_order, strict=True):
          plot_bins(ax, results[key], title)

          role, year = key
          if role == "lens":
              ax.set_xlim(0.0, 1.5)

      axes[0, 0].set_ylabel(r"Normalized $n_i(z)$")
      axes[1, 0].set_ylabel(r"Normalized $n_i(z)$")

      plt.suptitle("LSST survey preset tomography", fontsize=16)

      plt.tight_layout(rect=(0, 0, 1, 0.97))

Population statistics
---------------------

Analytical forecast populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Angular number densities can be allocated using either the parent
population or selected population convention.

In this example, the supplied LSST source density is interpreted as
the total density of the selected population.

.. code-block:: python

   from binny.surveys import (
       build_survey_tomography,
       survey_population_stats,
   )

   source = build_survey_tomography(
       "lsst",
       role="source",
       year="1",
       include_tomo_metadata=True,
   )

   population = survey_population_stats(
       source,
       fraction_mode="selected",
   )

   print(population["fractions"])
   print(population["angular_density_per_bin"])


To preserve population contributions relative to the parent
distribution instead:

.. code-block:: python

   population = survey_population_stats(
       source,
       fraction_mode="parent",
   )

   print(population["angular_density_per_bin"])


The appropriate convention depends on the population represented by
the supplied number density.

Catalogue population: LSST DP2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The LSST DP2 preset records a catalogue density measured before
the subsequent tomographic selections.

Its parent population convention is therefore specified directly
in the survey configuration.

.. code-block:: python

   from binny.surveys import (
       build_survey_tomography,
       survey_population_stats,
   )

   source = build_survey_tomography(
       "lsst",
       role="source",
       sample="dp2_r24p5",
       include_tomo_metadata=True,
   )

   population = survey_population_stats(source)

   print(population["fraction_mode"])
   print(population["angular_density_total"])
   print(population["angular_density_per_bin"])

Data provenance and licensing
-----------------------------

The LSST DP2 redshift distribution is derived from a
magnitude-selected and masked sample. Its provenance
and redistribution permissions remain under review.

See the :download:`survey data provenance and licensing documentation
<../../../src/binny/surveys/data/README.md>` for further information.
