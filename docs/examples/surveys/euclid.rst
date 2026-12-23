Euclid survey
=============

Binny can also be used with a Euclid-inspired survey preset containing
a photometric **source** sample and a spectroscopic **lens** sample.

In this simplified preset, the source sample follows the commonly used
Euclid weak-lensing redshift distribution with 10 explicit tomographic
bin edges, while the lens sample is represented as a spectroscopic
sample over the Euclid clustering redshift range.

.. dropdown:: Show Euclid YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/euclid_survey_specs.yaml
      :language: yaml
      :caption: Euclid survey configuration


Visualizing the preset
----------------------

The figure below loads the Euclid preset directly through Binny and
visualizes the resulting spectroscopic lens bins and photometric source
bins.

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
       results[role] = build_survey_tomography(
           "euclid",
           role=role,
           year="nominal",
           include_tomo_metadata=True,
       )


   fig, axes = plt.subplots(
       1,
       2,
       figsize=(11.5, 4.8),
   )

   panel_order = [
       ("lens", "Euclid lens bins"),
       ("source", "Euclid source bins"),
   ]

   for ax, (role, title) in zip(axes, panel_order, strict=True):
       plot_bins(ax, results[role], title)

   axes[0].set_xlim(0.75, 1.9)
   axes[1].set_xlim(0.0, 2.6)

   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plt.tight_layout()

.. dropdown:: Show Euclid plotting code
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
          results[role] = build_survey_tomography(
              "euclid",
              role=role,
              year="nominal",
              include_tomo_metadata=True,
          )


      fig, axes = plt.subplots(
          1,
          2,
          figsize=(11.5, 4.8),
      )

      panel_order = [
          ("lens", "Euclid lens bins"),
          ("source", "Euclid source bins"),
      ]

      for ax, (role, title) in zip(axes, panel_order, strict=True):
          plot_bins(ax, results[role], title)

      axes[0].set_xlim(0.75, 1.9)
      axes[1].set_xlim(0.0, 2.6)

      axes[0].set_ylabel(r"Normalized $n_i(z)$")

      plt.tight_layout()

Population statistics
---------------------

Per-bin comoving densities: Euclid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Euclid spectroscopic lens preset provides individual comoving
number densities associated with reference redshift intervals.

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


These densities are associated with the reference bin boundaries
and cannot be automatically assigned to different redshift intervals.

They are externally supplied densities rather than quantities
recomputed from the modeled redshift distributions.
