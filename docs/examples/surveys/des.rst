DES survey
==========

Binny also includes a simplified configuration inspired by the
tomographic setup used in the Dark Energy Survey (DES).

Compared to LSST, DES covers a smaller area of the sky and has lower
galaxy number densities, resulting in fewer tomographic bins and a
shallower redshift reach.

.. dropdown:: Show DES YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/des_survey_specs.yaml
      :language: yaml
      :caption: DES survey configuration


Visualizing the preset
----------------------

The figure below loads the DES preset directly through Binny and
visualizes the resulting lens and source tomographic bins.

.. plot::
   :include-source: False
   :width: 850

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

       ax.plot(z, np.zeros_like(z), color="k", linewidth=2.0)

       ax.set_title(title)
       ax.set_xlabel("Redshift $z$")


   results = {}

   for role in ["lens", "source"]:
       results[role] = build_survey_tomography(
           "des",
           role=role,
           year="y1",
           include_tomo_metadata=True,
       )


   fig, axes = plt.subplots(
       1,
       2,
       figsize=(10.5, 4.8),
   )

   panel_order = [
       ("lens", "DES lens bins"),
       ("source", "DES source bins"),
   ]

   for ax, (role, title) in zip(axes, panel_order, strict=True):
       plot_bins(ax, results[role], title)

       if role == "lens":
           ax.set_xlim(0.0, 1.0)

   axes[0].set_ylabel(r"Normalized $n_i(z)$")

   plt.tight_layout()

.. dropdown:: Show DES plotting code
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

          ax.plot(z, np.zeros_like(z), color="k", linewidth=2.0)

          ax.set_title(title)
          ax.set_xlabel("Redshift $z$")


      results = {}

      for role in ["lens", "source"]:
          results[role] = build_survey_tomography(
              "des",
              role=role,
              year="y1",
              include_tomo_metadata=True,
          )


      fig, axes = plt.subplots(
          1,
          2,
          figsize=(10.5, 4.8),
      )

      panel_order = [
          ("lens", "DES lens bins"),
          ("source", "DES source bins"),
      ]

      for ax, (role, title) in zip(axes, panel_order, strict=True):
          plot_bins(ax, results[role], title)

          if role == "lens":
              ax.set_xlim(0.0, 1.0)

      axes[0].set_ylabel(r"Normalized $n_i(z)$")

      plt.tight_layout()
