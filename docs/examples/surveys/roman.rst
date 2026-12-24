Roman survey
============

Binny provides analytical Roman forecast configurations based on
the High Latitude Survey (HLS) and wide survey scenarios
of :cite:t:`wenzl2022`.

These configurations describe photometric lens and source
populations for forecasting rather than calibrated observational
redshift distributions.

The source ellipticity dispersion follows the two-component
convention of the original forecast configuration, with
:math:`\sigma_e = 0.37`. This differs from the per-component
convention used in some newer Roman forecasts
:cite:p:`eifler2024`, with :math:`\sigma_e = 0.26`.

Available presets
-----------------

.. list-table:: Available Roman galaxy samples
   :header-rows: 1
   :class: binny-table compact-table

   * - Scenario
     - Role
     - Origin
   * - ``hls_optimistic``
     - Lens and source
     - Analytical forecast
   * - ``hls_conservative``
     - Lens and source
     - Analytical forecast
   * - ``wide``
     - Lens and source
     - Analytical forecast

.. dropdown:: Show Roman YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/roman_survey_specs.yaml
      :language: yaml
      :caption: Roman survey configuration


Loading a preset
----------------

The Roman forecast configurations are selected using the scenario
and galaxy sample role.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       "roman",
       scenario="hls_optimistic",
       role="source",
   )

The same interface supports ``hls_conservative`` and ``wide``,
with either ``role="lens"`` or ``role="source"``.

Tomographic redshift distributions
----------------------------------

The figure below loads the Roman preset directly through Binny and
visualizes the resulting photometric lens and source tomographic bins.
The top row compares the optimistic High Latitude Survey (HLS)
configuration against the conservative HLS configuration, while the
bottom row shows the wide survey configuration.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography


   def get_bin_colors(bin_dict):
       keys = sorted(bin_dict.keys())

       colors = get_colors(len(keys))

       return keys, colors


   def plot_bins(ax, result, title):
       z = result.z
       bin_dict = result.bins
       keys, colors = get_bin_colors(bin_dict)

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


   def plot_bins_dashed(ax, result):
       z = result.z
       bin_dict = result.bins
       keys, colors = get_bin_colors(bin_dict)

       for i, key in enumerate(keys):
           curve = np.asarray(bin_dict[key], dtype=float)

           ax.plot(
               z,
               curve,
               color="k",
               linewidth=1.8,
               linestyle="--",
               zorder=120 + i,
           )


   results = {}

   for scenario in ["hls_optimistic", "hls_conservative", "wide"]:
       for role in ["lens", "source"]:
           results[(role, scenario)] = build_survey_tomography(
               "roman",
               role=role,
               scenario=scenario,
               include_tomo_metadata=True,
           )


   fig, axes = plt.subplots(
       2,
       2,
       figsize=(11.5, 8.0),
   )

   plot_bins(
       axes[0, 0],
       results[("lens", "hls_optimistic")],
       "Roman HLS lens bins",
   )
   plot_bins_dashed(
       axes[0, 0],
       results[("lens", "hls_conservative")],
   )

   plot_bins(
       axes[0, 1],
       results[("source", "hls_optimistic")],
       "Roman HLS source bins",
   )
   plot_bins_dashed(
       axes[0, 1],
       results[("source", "hls_conservative")],
   )

   plot_bins(
       axes[1, 0],
       results[("lens", "wide")],
       "Roman wide lens bins",
   )

   plot_bins(
       axes[1, 1],
       results[("source", "wide")],
       "Roman wide source bins",
   )

   axes[0, 0].set_xlim(0.0, 4.0)
   axes[0, 1].set_xlim(0.0, 4.0)
   axes[1, 0].set_xlim(0.0, 4.0)
   axes[1, 1].set_xlim(0.0, 4.0)

   axes[0, 0].set_ylabel(r"Normalized $n_i(z)$")
   axes[1, 0].set_ylabel(r"Normalized $n_i(z)$")

   axes[0, 0].plot([], [], color="k", linewidth=1.8, label="HLS optimistic")
   axes[0, 0].plot(
       [],
       [],
       color="k",
       linewidth=1.8,
       linestyle="--",
       label="HLS conservative",
   )
   legend = axes[0, 0].legend(frameon=True, loc="upper left", framealpha=1.0, facecolor="white")
   legend.set_zorder(10000)

   plt.suptitle("Roman survey preset tomography", fontsize=16)

   plt.tight_layout(rect=(0, 0, 1, 0.97))

.. dropdown:: Show Roman plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography


      def get_bin_colors(bin_dict):
          keys = sorted(bin_dict.keys())

          colors = get_colors(len(keys))

          return keys, colors


      def plot_bins(ax, result, title):
          z = result.z
          bin_dict = result.bins
          keys, colors = get_bin_colors(bin_dict)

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


      def plot_bins_dashed(ax, result):
          z = result.z
          bin_dict = result.bins
          keys, colors = get_bin_colors(bin_dict)

          for i, key in enumerate(keys):
              curve = np.asarray(bin_dict[key], dtype=float)

              ax.plot(
                  z,
                  curve,
                  color="k",
                  linewidth=1.8,
                  linestyle="--",
                  zorder=120 + i,
              )


      results = {}

      for scenario in ["hls_optimistic", "hls_conservative", "wide"]:
          for role in ["lens", "source"]:
              results[(role, scenario)] = build_survey_tomography(
                  "roman",
                  role=role,
                  scenario=scenario,
                  include_tomo_metadata=True,
              )


      fig, axes = plt.subplots(
          2,
          2,
          figsize=(11.5, 8.0),
      )

      plot_bins(
          axes[0, 0],
          results[("lens", "hls_optimistic")],
          "Roman HLS lens bins",
      )
      plot_bins_dashed(
          axes[0, 0],
          results[("lens", "hls_conservative")],
      )

      plot_bins(
          axes[0, 1],
          results[("source", "hls_optimistic")],
          "Roman HLS source bins",
      )
      plot_bins_dashed(
          axes[0, 1],
          results[("source", "hls_conservative")],
      )

      plot_bins(
          axes[1, 0],
          results[("lens", "wide")],
          "Roman wide lens bins",
      )

      plot_bins(
          axes[1, 1],
          results[("source", "wide")],
          "Roman wide source bins",
      )

      axes[0, 0].set_xlim(0.0, 4.0)
      axes[0, 1].set_xlim(0.0, 4.0)
      axes[1, 0].set_xlim(0.0, 4.0)
      axes[1, 1].set_xlim(0.0, 4.0)

      axes[0, 0].set_ylabel(r"Normalized $n_i(z)$")
      axes[1, 0].set_ylabel(r"Normalized $n_i(z)$")

      axes[0, 0].plot([], [], color="k", linewidth=1.8, label="HLS optimistic")
      axes[0, 0].plot(
          [],
          [],
          color="k",
          linewidth=1.8,
          linestyle="--",
          label="HLS conservative",
      )
      legend = axes[0, 0].legend(frameon=True, loc="upper left", framealpha=1.0, facecolor="white")
      legend.set_zorder(10000)

      plt.suptitle("Roman survey preset tomography", fontsize=16)

      plt.tight_layout(rect=(0, 0, 1, 0.97))
