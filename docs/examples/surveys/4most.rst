4MOST survey
============

Binny provides analytical redshift distributions and tomographic
configurations for the 4-metre Multi-Object Spectroscopic Telescope
(4MOST) Cosmology Redshift Survey (CRS).

The configurations include bright galaxies (BGs) and luminous red
galaxies (LRGs), with magnitude-dependent redshift distributions,
spectroscopic forecasts and effective photometric redshift modelling.

.. list-table:: Available 4MOST CRS galaxy samples.
   :header-rows: 1
   :class: binny-table compact-table

   * - Population
     - Scenario
     - Sample
     - Bins
   * - BG magnitude selections
     - ``target``
     - ``crs_bg_r*``
     - 1 per selection
   * - Combined BG
     - ``target``
     - ``crs_bg``
     - 1
   * - BG spectroscopy
     - ``forecast``
     - ``crs_bg``
     - 3
   * - LRG parent
     - ``target``
     - ``crs_lrg``
     - 1
   * - LRG spectroscopy
     - ``forecast``
     - ``crs_lrg``
     - 3
   * - LRG photometric selection
     - ``photometric``
     - ``crs_lrg``
     - 6

All configurations describe analytical target populations or
forecast models rather than released observational redshift
distributions.

Available presets
-----------------

.. code-block:: python

   from pprint import pprint
   from binny.surveys import list_survey_presets

   pprint(list_survey_presets("4most"))

Loading a preset
----------------

.. code-block:: python

   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       "4most",
       role="lens",
       scenario="forecast",
       sample="crs_lrg",
       include_tomo_metadata=True,
       include_survey_metadata=True,
   )

   z = result.z
   nz = result.nz
   bins = result.bins

The individual tomographic distributions are normalized
independently by default.

The cosmology-dependent LRG distributions require the Python
Core Cosmology Library (PyCCL).

Redshift calibration
--------------------

Bright galaxy distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The magnitude-dependent BG distributions follow the analytical
fits reported in Table 2 of Bandi et al.

The distributions are described by the Smail-like form

.. math::

   n(z) \propto
   z^\alpha \exp\left[-\left(\frac{z}{z_0}\right)^\beta\right].

.. list-table:: Magnitude-dependent BG redshift distributions.
   :header-rows: 1
   :class: binny-table compact-table

   * - Magnitude interval
     - Alpha
     - Beta
     - z0
   * - 16.25–17.25
     - 13.511
     - 1.633
     - 0.045
   * - 17.25–17.75
     - 12.893
     - 1.269
     - 0.030
   * - 17.75–18.25
     - 11.976
     - 1.126
     - 0.025
   * - 18.25–18.75
     - 11.269
     - 1.041
     - 0.024
   * - 18.75–19.25
     - 8.367
     - 1.259
     - 0.061

The combined BG distribution is constructed as a
population-weighted mixture of the normalized magnitude-dependent
distributions:

.. math::

   n(z) =
   \frac{\sum_i N_i n_i(z)}{\sum_i N_i}.

The relative population weights are obtained from proxy galaxy
counts from the Dark Energy Spectroscopic Instrument (DESI)
Data Release 1 (DR1), reported in Table 3 of Bandi et al.

The combined distribution covers the magnitude intervals for
which analytical fits are available.

Luminous red galaxy distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The LRG parent distribution is approximated by a population
with constant comoving number density over the adopted
redshift interval:

.. math::

   n(z) \propto
   \frac{\mathrm{d}V_{\mathrm{c}}}
        {\mathrm{d}z\,\mathrm{d}\Omega},
   \qquad 0.4 \leq z \leq 1.0.

This is an analytical approximation adopted by Binny, rather
than a published fit to the true-redshift distribution.

The photometric configuration uses an effective Gaussian
redshift uncertainty,

.. math::

   \sigma_z(z) = \sigma_0(1+z),

where the effective scatter is obtained by averaging the
redshift-equivalent velocity-smearing values reported by
Bandi et al.

The original bin-dependent values are retained in the
configuration metadata. The effective Gaussian model is
not an independently calibrated conditional photo-z distribution.

Tomographic sample selection
----------------------------

The spectroscopic forecast boundaries follow Verdier et al.

.. math::

   z_{\mathrm{BG}} = \{0.1, 0.2, 0.3, 0.4\},

.. math::

   z_{\mathrm{LRG}} = \{0.4, 0.6, 0.8, 1.0\}.

The photometric LRG selection follows the six redshift
intervals considered by Bandi et al.

.. math::

   z_{\mathrm{phot}} =
   \{0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}.

The photometric boundaries describe selection in estimated
redshift rather than sharp boundaries in true redshift.

.. dropdown:: Show 4MOST YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/4most_survey_specs.yaml
      :language: yaml

Data access and reproducibility
-------------------------------

All analytical parameters are included in the packaged
survey configuration.

No external catalogue downloads are required to construct
the distributions. The original galaxy catalogues and
clustering measurements are not distributed with these presets.

Tomographic redshift distributions
----------------------------------

The following figure compares the BG spectroscopic forecast,
the LRG spectroscopic forecast and the LRG photometric
configuration.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.surveys import build_survey_tomography
   from binny.style import get_colors

   samples = [
       ("forecast", "crs_bg", "BG spectroscopy", (0.05, 0.45)),
       ("forecast", "crs_lrg", "LRG spectroscopy", (0.35, 1.05)),
       ("photometric", "crs_lrg", "LRG photometry", (0.35, 1.05)),
   ]

   fig, axes = plt.subplots(1, len(samples), figsize=(14, 4))

   for ax, (scenario, sample, title, limits) in zip(
       axes, samples, strict=True
   ):
       result = build_survey_tomography(
           "4most",
           role="lens",
           scenario=scenario,
           sample=sample,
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
       ax.set_xlim(*limits)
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

.. dropdown:: Show tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt

      from binny.surveys import build_survey_tomography
      from binny.style import get_colors

      samples = [
          ("forecast", "crs_bg", "BG spectroscopy", (0.05, 0.45)),
          ("forecast", "crs_lrg", "LRG spectroscopy", (0.35, 1.05)),
          ("photometric", "crs_lrg", "LRG photometry", (0.35, 1.05)),
      ]

      fig, axes = plt.subplots(1, len(samples), figsize=(14, 4))

      for ax, (scenario, sample, title, limits) in zip(
          axes, samples, strict=True
      ):
          result = build_survey_tomography(
              "4most",
              role="lens",
              scenario=scenario,
              sample=sample,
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
          ax.set_xlim(*limits)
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

Parent redshift distributions
-----------------------------

Magnitude-dependent bright galaxy distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following figure compares all five published
magnitude-dependent BG distributions. The combined
population-weighted distribution is shown separately
as a dashed black curve.

All curves are normalized to unit integral.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.surveys import (
       build_survey_tomography,
       load_survey_config,
   )
   from binny.style import get_colors

   entries = load_survey_config("4most")["tomography"]

   samples = [
       entry for entry in entries
       if entry["scenario"] == "target"
       and entry["sample"].startswith("crs_bg_r")
   ]

   fig, ax = plt.subplots(figsize=(9, 5))

   colors = get_colors(len(samples))

   for entry, color in zip(samples, colors, strict=True):
       result = build_survey_tomography(
           "4most",
           role="lens",
           scenario="target",
           sample=entry["sample"],
       )

       selection = entry["sample_properties"]["selection"]
       lower, upper = selection["magnitude_range"]

       ax.plot(
           result.z,
           result.nz,
           color=color,
           linewidth=2.0,
           label=rf"${lower:g} < r < {upper:g}$",
       )

   parent = build_survey_tomography(
       "4most",
       role="lens",
       scenario="target",
       sample="crs_bg",
   )

   ax.plot(
       parent.z,
       parent.nz,
       color="k",
       linestyle="--",
       linewidth=1.8,
       label="Combined BG",
       zorder=30,
   )

   ax.axhline(0.0, color="k", linewidth=2.0)
   ax.set_xlim(0.0, 0.65)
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

.. dropdown:: Show magnitude-dependent distribution code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt

      from binny.surveys import (
          build_survey_tomography,
          load_survey_config,
      )
      from binny.style import get_colors

      entries = load_survey_config("4most")["tomography"]

      samples = [
          entry for entry in entries
          if entry["scenario"] == "target"
          and entry["sample"].startswith("crs_bg_r")
      ]

      fig, ax = plt.subplots(figsize=(9, 5))

      colors = get_colors(len(samples))

      for entry, color in zip(samples, colors, strict=True):
          result = build_survey_tomography(
              "4most",
              role="lens",
              scenario="target",
              sample=entry["sample"],
          )

          selection = entry["sample_properties"]["selection"]
          lower, upper = selection["magnitude_range"]

          ax.plot(
              result.z,
              result.nz,
              color=color,
              linewidth=2.0,
              label=rf"${lower:g} < r < {upper:g}$",
          )

      parent = build_survey_tomography(
          "4most",
          role="lens",
          scenario="target",
          sample="crs_bg",
      )

      ax.plot(
          parent.z,
          parent.nz,
          color="k",
          linestyle="--",
          linewidth=1.8,
          label="Combined BG",
          zorder=30,
      )

      ax.axhline(0.0, color="k", linewidth=2.0)
      ax.set_xlim(0.0, 0.65)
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

Combined BG and LRG populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The two analytical parent distributions are compared below.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.surveys import build_survey_tomography
   from binny.style import get_colors

   samples = {
       "crs_bg": "Bright galaxies",
       "crs_lrg": "Luminous red galaxies",
   }

   fig, ax = plt.subplots(figsize=(9, 5))

   colors = get_colors(len(samples))

   for (sample, label), color in zip(
       samples.items(), colors, strict=True
   ):
       result = build_survey_tomography(
           "4most",
           role="lens",
           scenario="target",
           sample=sample,
       )

       ax.plot(
           result.z,
           result.nz,
           color=color,
           linewidth=2.0,
           label=label,
       )

   ax.axhline(0.0, color="k", linewidth=2.0)
   ax.set_xlim(0.0, 1.1)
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
      from binny.style import get_colors

      samples = {
          "crs_bg": "Bright galaxies",
          "crs_lrg": "Luminous red galaxies",
      }

      fig, ax = plt.subplots(figsize=(9, 5))

      colors = get_colors(len(samples))

      for (sample, label), color in zip(
          samples.items(), colors, strict=True
      ):
          result = build_survey_tomography(
              "4most",
              role="lens",
              scenario="target",
              sample=sample,
          )

          ax.plot(
              result.z,
              result.nz,
              color=color,
              linewidth=2.0,
              label=label,
          )

      ax.axhline(0.0, color="k", linewidth=2.0)
      ax.set_xlim(0.0, 1.1)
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

The analytical parent distributions can be divided into
alternative tomographic configurations.

The following examples use deterministic selections in
true redshift, without spectroscopic incompleteness or
photometric redshift uncertainties.

Equidistant and equipopulated bins
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``normalize_bins=False``, the individual distributions
retain their relative population contributions.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.surveys import build_survey_tomography
   from binny.style import get_colors

   samples = [
       ("crs_bg", "BG", (0.1, 0.4)),
       ("crs_lrg", "LRG", (0.4, 1.0)),
   ]

   schemes = {
       "equidistant": "Equidistant",
       "equal_number": "Equipopulated",
   }

   fig, axes = plt.subplots(
       len(samples),
       len(schemes),
       figsize=(11.5, 8.5),
       squeeze=False,
   )

   for row, (sample, name, limits) in enumerate(samples):
       for col, (scheme, label) in enumerate(schemes.items()):
           ax = axes[row, col]

           result = build_survey_tomography(
               "4most",
               role="lens",
               scenario="target",
               sample=sample,
               overrides={
                   "kind": "deterministic",
                   "bins": {
                       "scheme": scheme,
                       "range": list(limits),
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

           z_min, z_max = limits
           padding = 0.05 * (z_max - z_min)

           ax.set_xlim(z_min - padding, z_max + padding)
           ax.set_ylim(bottom=0.0)
           ax.set_xlabel(r"$z$")
           ax.set_ylabel(r"$n_i(z)$")
           ax.set_title(f"{name}: {label}")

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

.. dropdown:: Show custom tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt

      from binny.surveys import build_survey_tomography
      from binny.style import get_colors

      samples = [
          ("crs_bg", "BG", (0.1, 0.4)),
          ("crs_lrg", "LRG", (0.4, 1.0)),
      ]

      schemes = {
          "equidistant": "Equidistant",
          "equal_number": "Equipopulated",
      }

      fig, axes = plt.subplots(
          len(samples),
          len(schemes),
          figsize=(11.5, 8.5),
          squeeze=False,
      )

      for row, (sample, name, limits) in enumerate(samples):
          for col, (scheme, label) in enumerate(schemes.items()):
              ax = axes[row, col]

              result = build_survey_tomography(
                  "4most",
                  role="lens",
                  scenario="target",
                  sample=sample,
                  overrides={
                      "kind": "deterministic",
                      "bins": {
                          "scheme": scheme,
                          "range": list(limits),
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

              z_min, z_max = limits
              padding = 0.05 * (z_max - z_min)

              ax.set_xlim(z_min - padding, z_max + padding)
              ax.set_ylim(bottom=0.0)
              ax.set_xlabel(r"$z$")
              ax.set_ylabel(r"$n_i(z)$")
              ax.set_title(f"{name}: {label}")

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

Binning in redshift and comoving distance
-----------------------------------------

Tomographic boundaries can be defined in redshift :math:`z`
or comoving radial distance :math:`\chi`.

The transformation preserves galaxy population fractions:

.. math::

   n_\chi(\chi)\,\mathrm{d}\chi = n_z(z)\,\mathrm{d}z.

Equidistant binning depends on the chosen coordinate,
whereas equipopulated binning is invariant under a
monotonic coordinate transformation up to numerical
integration and interpolation accuracy.

The cosmology is obtained from the LRG redshift model
configuration.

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
   from binny.surveys import (
       build_survey_tomography,
       load_survey_config,
   )

   entries = load_survey_config("4most")["tomography"]

   lrg = next(
       entry for entry in entries
       if entry["scenario"] == "target"
       and entry["sample"] == "crs_lrg"
   )

   cosmo = ccl.Cosmology(**lrg["nz"]["params"]["cosmology"])

   samples = [
       ("crs_bg", "4MOST BG", (0.1, 0.4)),
       ("crs_lrg", "4MOST LRG", (0.4, 1.0)),
   ]

   n_bins = 5

   for sample, name, limits in samples:
       parent = build_survey_tomography(
           "4most",
           role="lens",
           scenario="target",
           sample=sample,
       )

       z_min, z_max = limits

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
                   "range": list(limits),
               },
           ),
           (
               r"Equipopulated in $z$",
               {
                   "scheme": "equal_number",
                   "n_bins": n_bins,
                   "range": list(limits),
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
               "4most",
               role="lens",
               scenario="target",
               sample=sample,
               overrides={
                   "kind": "deterministic",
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
      from binny.surveys import (
          build_survey_tomography,
          load_survey_config,
      )

      entries = load_survey_config("4most")["tomography"]

      lrg = next(
          entry for entry in entries
          if entry["scenario"] == "target"
          and entry["sample"] == "crs_lrg"
      )

      cosmo = ccl.Cosmology(**lrg["nz"]["params"]["cosmology"])

      samples = [
          ("crs_bg", "4MOST BG", (0.1, 0.4)),
          ("crs_lrg", "4MOST LRG", (0.4, 1.0)),
      ]

      n_bins = 5

      for sample, name, limits in samples:
          parent = build_survey_tomography(
              "4most",
              role="lens",
              scenario="target",
              sample=sample,
          )

          z_min, z_max = limits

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
                      "range": list(limits),
                  },
              ),
              (
                  r"Equipopulated in $z$",
                  {
                      "scheme": "equal_number",
                      "n_bins": n_bins,
                      "range": list(limits),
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
                  "4most",
                  role="lens",
                  scenario="target",
                  sample=sample,
                  overrides={
                      "kind": "deterministic",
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

The custom bin counts are illustrative and do not represent
official 4MOST analysis configurations.

Survey properties
-----------------

The survey configuration retains the available target
selection, calibration and forecast properties.

.. code-block:: python

   from pprint import pprint
   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       "4most",
       role="lens",
       scenario="forecast",
       sample="crs_lrg",
       include_survey_metadata=True,
   )

   pprint(result.spec["sample_properties"])
   pprint(result.survey_metadata)

Spectroscopic completeness
~~~~~~~~~~~~~~~~~~~~~~~~~~

The five-year spectroscopic completeness assumptions
follow the survey simulations reported by Verdier et al.

.. list-table:: CRS forecast properties.
   :header-rows: 1
   :class: binny-table compact-table

   * - Population
     - Area (deg²)
     - Completeness
     - Linear galaxy bias
   * - BG
     - 5700
     - 0.87
     - 1.34, 1.34, 1.34
   * - LRG
     - 5700
     - 0.67
     - 1.93, 2.08, 2.31

These completeness values describe expected spectroscopic
success fractions, not photometric redshift outlier fractions.

Population statistics
---------------------

The LRG configurations include the approximate target
angular number density of 400 galaxies per square degree.

.. code-block:: python

   from binny.surveys import survey_population_stats

   population = survey_population_stats(result)

   print(population["fractions"])
   print(population["angular_density_per_bin"])

.. list-table:: LRG angular population densities.
   :header-rows: 1
   :class: binny-table compact-table

   * - Scenario
     - Density (deg⁻²)
     - Density (arcmin⁻²)
   * - Target
     - 400
     - 0.11111
   * - Spectroscopic forecast
     - 268
     - 0.07444
   * - Photometric selection
     - 400
     - 0.11111

The spectroscopic forecast applies the completeness to
the parent population. The photometric configuration
distributes the adopted selected-sample density among
the six photometric bins.

The photometric density is a normalization assumption,
not an independent prediction of the selection efficiency.

Absolute BG angular densities are not assigned to the
magnitude-restricted proxy distributions because the
published total target density refers to a broader selection.

Analysis metadata
-----------------

The survey configuration retains the reference cosmology,
galaxy bias assumptions and calibration provenance.

.. code-block:: python

   from pprint import pprint
   from binny.surveys import load_survey_config

   cfg = load_survey_config("4most")

   pprint(cfg["survey_meta"].get("analysis", {}))

   lrg = next(
       entry for entry in cfg["tomography"]
       if entry["scenario"] == "target"
       and entry["sample"] == "crs_lrg"
   )

   pprint(lrg["nz"]["params"]["cosmology"])

The cosmology supplied to the volume-limited redshift model
determines its comoving volume weighting.

Descriptive analysis metadata does not automatically
impose cosmological analysis cuts or correlation selections.

References
----------

* `Bandi et al. <https://arxiv.org/abs/2510.02449>`_.
* `Verdier et al. <https://arxiv.org/abs/2508.07311>`_.
* `4MOST official website <https://www.4most.eu/>`_.
* `CRS clustering analysis repository
  <https://github.com/BehnoodBandi/crs_clustering>`_.

Data provenance and licensing
-----------------------------

The 4MOST configurations use published analytical parameters,
relative population counts and forecast assumptions.

The magnitude-dependent BG distributions reproduce the
published analytical parametrizations. The volume-limited
LRG parent and effective Gaussian photometric redshift
model are approximations implemented by Binny.

No original survey catalogues, digitized distributions or
external clustering data products are redistributed.
