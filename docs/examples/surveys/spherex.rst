SPHEREx survey
==============

Binny provides forecast configurations for the Spectro-Photometer
for the History of the Universe, Epoch of Reionization and Ices
Explorer (SPHEREx).

The configurations describe galaxy clustering populations with
different redshift measurement precisions. They are reconstructed
forecast distributions rather than calibrated observational
catalogue distributions.

Available presets
-----------------

.. list-table:: Available SPHEREx forecast configurations
   :header-rows: 1
   :class: binny-table compact-table

   * - Scenario
     - Samples
     - Parent reconstruction
     - Tomographic bins
   * - ``v28``
     - 1–5
     - Piecewise-constant comoving density
     - 11 per sample
   * - ``khek24``
     - 1
     - Log-cubic comoving density
     - 11
   * - ``powerfull26``
     - 1–5
     - Log-cubic comoving density
     - 279, 84, 28, 9, 5

All configurations use ``role="lens"``.

The native forecast intervals are adopted as observed-redshift
bins in the v28 and Khek24 configurations. The Khek24 tomography [Khek24]_
is a Binny convenience configuration rather than a reproduction
of the original spherical Fourier–Bessel analysis.

.. dropdown:: Show SPHEREx YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/spherex_survey_specs.yaml
      :language: yaml
      :caption: SPHEREx survey configuration

Loading a preset
----------------

.. code-block:: python

   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       "spherex",
       role="lens",
       scenario="powerfull26",
       sample="sample_1",
       include_tomo_metadata=True,
   )

   print(result.n_bins)

The same interface supports the remaining precision populations
and forecast scenarios.

Redshift precision populations
------------------------------

The original SPHEREx forecast [Dore14]_ and the v28 forecast
specifications [SPHERExV28]_ divide galaxies into five
disjoint redshift-precision populations.

.. list-table:: Redshift precision specifications
   :header-rows: 1
   :class: binny-table compact-table

   * - Sample
     - Precision range
     - Adopted scatter amplitude
   * - ``sample_1``
     - 0–0.003
     - 0.003
   * - ``sample_2``
     - 0.003–0.01
     - 0.01
   * - ``sample_3``
     - 0.01–0.03
     - 0.03
   * - ``sample_4``
     - 0.03–0.1
     - 0.1
   * - ``sample_5``
     - 0.1–0.2
     - 0.2

Following the v28 forecast specifications [SPHERExV28]_,
each population uses its upper precision bound as the
Gaussian redshift scatter amplitude, with scatter proportional
to ``1 + z``.

Zero redshift bias and catastrophic outlier fraction are assumed.
The standard Binny photometric redshift assignment model is used.


Data access and reproducibility
-------------------------------

The original forecast specifications are available from the
`SPHEREx Public-products repository
<https://github.com/SPHEREx/Public-products>`_.

Binny uses the comoving number density
specifications from ``galaxy_density_v28_base_cbe.txt``.

The original product is not bundled. Its numerical specifications
are recorded in the survey configuration.

The PowerFull implementation [PowerFull26]_ was consulted to verify the
Gaussian redshift assignment, observed-redshift binning and
population normalization conventions.

The original PowerFull HDF5 calibration was unavailable.
Consequently, the smooth parent distributions are independent
reconstructions rather than exact reproductions of that calibration.

Parent redshift distributions
-----------------------------

The comoving galaxy number density is converted to a differential
angular number density using

.. math::

   \frac{\mathrm{d}N}{\mathrm{d}z\,\mathrm{d}\Omega}
   =
   \bar{n}_{\mathrm{com}}(z)
   \frac{\mathrm{d}V_{\mathrm{c}}}
        {\mathrm{d}z\,\mathrm{d}\Omega}.

The original comoving densities are converted from
:math:`h^3\,\mathrm{Mpc}^{-3}` to
:math:`\mathrm{Mpc}^{-3}`.

The v28 configuration assumes constant comoving density within
each native redshift interval [SPHERExV28]_. Motivated by the smooth radial selection functions used in
[Khek24]_ and [PowerFull26]_, Binny uses
cubic interpolation in log density at the interval midpoints,
with bounded linear extrapolation in log density.

The following figure shows the normalized parent distributions
and absolute angular densities for all five precision populations.
The main panels show the smooth reconstructions, while the insets
show the native v28 distributions using the same population colours.


.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt

   from binny.style import get_colors
   from binny.surveys import (
       build_survey_tomography,
       load_survey_config,
   )

   entries = load_survey_config("spherex")["tomography"]

   samples = [
       entry["sample"]
       for entry in entries
       if entry["scenario"] == "v28"
   ]

   colors = get_colors(len(samples))

   fig, axes = plt.subplots(
       2, 1,
       figsize=(11, 10),
       sharex=True,
   )

   insets = [
       ax.inset_axes([0.49, 0.24, 0.47, 0.48])
       for ax in axes
   ]

   for sample, color in zip(samples, colors, strict=True):
       for scenario, targets in [
           ("powerfull26", axes),
           ("v28", insets),
       ]:
           result = build_survey_tomography(
               "spherex",
               role="lens",
               scenario=scenario,
               sample=sample,
           )

           density = result.spec["sample_properties"][
               "number_density"
           ]["n_gal_arcmin2"]

           sigma0 = result.spec["uncertainties"]["scatter_scale"]

           curves = [
               result.nz,
               density * result.nz,
           ]

           for ax, curve in zip(targets, curves, strict=True):
               ax.plot(
                   result.z,
                   curve,
                   color=color,
                   linestyle="-" if scenario == "powerfull26" else "--",
                   linewidth=2.2 if scenario == "powerfull26" else 1.5,
                   label=rf"$\sigma_0={sigma0:g}$",
               )

   axes[0].set_ylabel(r"Normalized $n(z)$")
   axes[1].set_ylabel(
       r"$\mathrm{d}N/(\mathrm{d}z\,\mathrm{d}\Omega)$"
       r" [arcmin$^{-2}$]"
   )

   axes[0].set_title("Normalized parent distributions")
   axes[1].set_title("Absolute angular distributions")
   axes[1].set_xlabel(r"$z$")

   for ax in axes:
       ax.set_xlim(0.0, 3.0)
       ax.set_ylim(bottom=0.0)

       ax.legend(
           loc="upper right",
           bbox_to_anchor=(0.98, 0.98),
           ncol=2,
           frameon=True, framealpha=1.0, facecolor="white",
           fontsize=10,
       )

   for ax in insets:
       ax.set_title("Native v28", fontsize=11)
       ax.set_xlim(0.0, 3.0)
       ax.set_ylim(bottom=0.0)
       ax.set_xticks([0, 1, 2, 3])
       ax.tick_params(labelsize=9)
       ax.set_xlabel(r"$z$", fontsize=10)

   fig.tight_layout(h_pad=1.5)
   plt.show()

.. dropdown:: Show parent distribution plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt

      from binny.style import get_colors
      from binny.surveys import (
          build_survey_tomography,
          load_survey_config,
      )

      entries = load_survey_config("spherex")["tomography"]

      samples = [
          entry["sample"]
          for entry in entries
          if entry["scenario"] == "v28"
      ]

      colors = get_colors(len(samples))

      fig, axes = plt.subplots(
          2, 1,
          figsize=(11, 10),
          sharex=True,
      )

      insets = [
          ax.inset_axes([0.49, 0.24, 0.47, 0.48])
          for ax in axes
      ]

      for sample, color in zip(samples, colors, strict=True):
          for scenario, targets in [
              ("powerfull26", axes),
              ("v28", insets),
          ]:
              result = build_survey_tomography(
                  "spherex",
                  role="lens",
                  scenario=scenario,
                  sample=sample,
              )

              density = result.spec["sample_properties"][
                  "number_density"
              ]["n_gal_arcmin2"]

              sigma0 = result.spec["uncertainties"]["scatter_scale"]

              curves = [
                  result.nz,
                  density * result.nz,
              ]

              for ax, curve in zip(targets, curves, strict=True):
                  ax.plot(
                      result.z,
                      curve,
                      color=color,
                      linestyle="-" if scenario == "powerfull26" else "--",
                      linewidth=2.2 if scenario == "powerfull26" else 1.5,
                      label=rf"$\sigma_0={sigma0:g}$",
                  )

      axes[0].set_ylabel(r"Normalized $n(z)$")
      axes[1].set_ylabel(
          r"$\mathrm{d}N/(\mathrm{d}z\,\mathrm{d}\Omega)$"
          r" [arcmin$^{-2}$]"
      )

      axes[0].set_title("Normalized parent distributions")
      axes[1].set_title("Absolute angular distributions")
      axes[1].set_xlabel(r"$z$")

      for ax in axes:
          ax.set_xlim(0.0, 3.0)
          ax.set_ylim(bottom=0.0)

          ax.legend(
              loc="upper right",
              bbox_to_anchor=(0.98, 0.98),
              ncol=2,
              frameon=True, framealpha=1.0, facecolor="white",
              fontsize=10,
          )

      for ax in insets:
          ax.set_title("Native v28", fontsize=11)
          ax.set_xlim(0.0, 3.0)
          ax.set_ylim(bottom=0.0)
          ax.set_xticks([0, 1, 2, 3])
          ax.tick_params(labelsize=9)
          ax.set_xlabel(r"$z$", fontsize=10)

      fig.tight_layout(h_pad=1.5)
      plt.show()


Comoving number densities
~~~~~~~~~~~~~~~~~~~~~~~~~

The native and reconstructed comoving densities are shown below.
A logarithmic density axis illustrates the large dynamic range
of the forecast populations.


.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from binny.cosmology.ccl_wrappers import comoving_volume_weight
   from binny.nz import comoving_density_distribution
   from binny.style import get_colors
   from binny.surveys import load_survey_config

   entries = load_survey_config("spherex")["tomography"]

   native = {
       entry["sample"]: entry
       for entry in entries
       if entry["scenario"] == "v28"
   }

   smooth = {
       entry["sample"]: entry
       for entry in entries
       if entry["scenario"] == "powerfull26"
   }

   colors = get_colors(len(native))
   fig, ax = plt.subplots(figsize=(10, 5.5))

   for (sample, entry), color in zip(
       native.items(), colors, strict=True
   ):
       params = entry["nz"]["params"]
       sigma0 = entry["uncertainties"]["scatter_scale"]

       ax.stairs(
           params["density_input"],
           params["z_input"],
           color=color,
           linestyle="--",
           linewidth=1.5,
           baseline=None,
       )

       params = dict(smooth[sample]["nz"]["params"])
       params["normalize"] = False

       cosmo = ccl.Cosmology(**params["cosmology"])
       z = np.linspace(1e-4, 4.6, 3000)

       density = (
           comoving_density_distribution(z, **params)
           / comoving_volume_weight(cosmo, z)
       )

       ax.plot(
           z, density,
           color=color,
           linewidth=1.8,
           label=rf"$\sigma_0={sigma0:g}$",
       )

   ax.plot([], [], "k--", label="Native intervals")
   ax.plot([], [], "k-", label="Log-cubic reconstruction")

   ax.set_yscale("log")
   ax.set_xlabel(r"$z$")
   ax.set_ylabel(r"$\bar{n}_{\mathrm{com}}(z)$ [Mpc$^{-3}$]")
   ax.set_xlim(0.0, 4.6)
   ax.legend(frameon=True, framealpha=1.0, facecolor="white")

   fig.tight_layout()
   plt.show()

.. dropdown:: Show comoving density plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np
      import pyccl as ccl

      from binny.cosmology.ccl_wrappers import comoving_volume_weight
      from binny.nz import comoving_density_distribution
      from binny.style import get_colors
      from binny.surveys import load_survey_config

      entries = load_survey_config("spherex")["tomography"]

      native = {
          entry["sample"]: entry
          for entry in entries
          if entry["scenario"] == "v28"
      }

      smooth = {
          entry["sample"]: entry
          for entry in entries
          if entry["scenario"] == "powerfull26"
      }

      colors = get_colors(len(native))
      fig, ax = plt.subplots(figsize=(10, 5.5))

      for (sample, entry), color in zip(
          native.items(), colors, strict=True
      ):
          params = entry["nz"]["params"]
          sigma0 = entry["uncertainties"]["scatter_scale"]

          ax.stairs(
              params["density_input"],
              params["z_input"],
              color=color,
              linestyle="--",
              linewidth=1.5,
              baseline=None,
          )

          params = dict(smooth[sample]["nz"]["params"])
          params["normalize"] = False

          cosmo = ccl.Cosmology(**params["cosmology"])
          z = np.linspace(1e-4, 4.6, 3000)

          density = (
              comoving_density_distribution(z, **params)
              / comoving_volume_weight(cosmo, z)
          )

          ax.plot(
              z, density,
              color=color,
              linewidth=1.8,
              label=rf"$\sigma_0={sigma0:g}$",
          )

      ax.plot([], [], "k--", label="Native intervals")
      ax.plot([], [], "k-", label="Log-cubic reconstruction")

      ax.set_yscale("log")
      ax.set_xlabel(r"$z$")
      ax.set_ylabel(r"$\bar{n}_{\mathrm{com}}(z)$ [Mpc$^{-3}$]")
      ax.set_xlim(0.0, 4.6)
      ax.legend(frameon=True, framealpha=1.0, facecolor="white")

      fig.tight_layout()
      plt.show()


Tomographic redshift distributions
----------------------------------

Native forecast tomography
~~~~~~~~~~~~~~~~~~~~~~~~~~

The native redshift intervals are used as observed-redshift
boundaries for each precision population.

Increasing redshift uncertainty broadens the true-redshift
distributions and increases their overlap.


.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import (
       build_survey_tomography,
       load_survey_config,
   )

   scenario = "v28"

   entries = [
       entry
       for entry in load_survey_config("spherex")["tomography"]
       if entry["scenario"] == scenario
   ]

   fig, axes = plt.subplots(
       int(np.ceil(len(entries) / 2)),
       2,
       figsize=(12, 10),
       squeeze=False,
   )

   for ax, entry in zip(axes.flat, entries):
       result = build_survey_tomography(
           "spherex",
           role="lens",
           scenario=scenario,
           sample=entry["sample"],
       )

       sigma0 = entry["uncertainties"]["scatter_scale"]
       colors = get_colors(result.n_bins)

       keys = list(result.bins)

       if result.n_bins > 50:
           keys = [
               i for i in keys
               if 0.8 <= result.z[np.argmax(result.bins[i])] <= 1.2
           ]

       for i in keys:
           curve = result.bins[i]

           ax.fill_between(
               result.z, 0.0, curve,
               color=colors[i],
               alpha=0.65,
               linewidth=0.0,
           )

           ax.plot(
               result.z, curve,
               color="k",
               linewidth=0.8 if len(keys) > 30 else 1.8,
           )

       ax.axhline(0.0, color="k", linewidth=2.0)

       if result.n_bins > 50:
           ax.set_xlim(0.75, 1.25)
           suffix = " (zoom)"
       else:
           ax.set_xlim(0.0, 4.6)
           suffix = ""

       ax.set_ylim(bottom=0.0)
       ax.set_xlabel(r"$z$")
       ax.set_ylabel(r"Normalized $n_i(z)$")

       ax.set_title(
           rf"$\sigma_0={sigma0:g}$: "
           f"{result.n_bins} bins{suffix}"
       )

   for ax in list(axes.flat)[len(entries):]:
       ax.set_visible(False)

   fig.suptitle(f"SPHEREx {scenario} tomography", fontsize=16)
   fig.tight_layout()
   plt.show()

.. dropdown:: Show native tomography plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import (
          build_survey_tomography,
          load_survey_config,
      )

      scenario = "v28"

      entries = [
          entry
          for entry in load_survey_config("spherex")["tomography"]
          if entry["scenario"] == scenario
      ]

      fig, axes = plt.subplots(
          int(np.ceil(len(entries) / 2)),
          2,
          figsize=(12, 10),
          squeeze=False,
      )

      for ax, entry in zip(axes.flat, entries):
          result = build_survey_tomography(
              "spherex",
              role="lens",
              scenario=scenario,
              sample=entry["sample"],
          )

          sigma0 = entry["uncertainties"]["scatter_scale"]
          colors = get_colors(result.n_bins)

          keys = list(result.bins)

          if result.n_bins > 50:
              keys = [
                  i for i in keys
                  if 0.8 <= result.z[np.argmax(result.bins[i])] <= 1.2
              ]

          for i in keys:
              curve = result.bins[i]

              ax.fill_between(
                  result.z, 0.0, curve,
                  color=colors[i],
                  alpha=0.65,
                  linewidth=0.0,
              )

              ax.plot(
                  result.z, curve,
                  color="k",
                  linewidth=0.8 if len(keys) > 30 else 1.8,
              )

          ax.axhline(0.0, color="k", linewidth=2.0)

          if result.n_bins > 50:
              ax.set_xlim(0.75, 1.25)
              suffix = " (zoom)"
          else:
              ax.set_xlim(0.0, 4.6)
              suffix = ""

          ax.set_ylim(bottom=0.0)
          ax.set_xlabel(r"$z$")
          ax.set_ylabel(r"Normalized $n_i(z)$")

          ax.set_title(
              rf"$\sigma_0={sigma0:g}$: "
              f"{result.n_bins} bins{suffix}"
          )

      for ax in list(axes.flat)[len(entries):]:
          ax.set_visible(False)

      fig.suptitle(f"SPHEREx {scenario} tomography", fontsize=16)
      fig.tight_layout()
      plt.show()


PowerFull tomography
~~~~~~~~~~~~~~~~~~~~

Following [PowerFull26]_, the PowerFull configuration uses
logarithmically spaced observed-redshift boundaries between
0.05 and 4.6.

The number of bins is

.. math::

   N_{\mathrm{bin}}=
   \left\lceil
   \frac{
       \ln[(1+z_{\max})/(1+z_{\min})]
   }{2\sigma_0}
   \right\rceil.

The boundaries are

.. math::

   1+z_i=(1+z_{\min})
   \exp\left[
       \frac{i}{N_{\mathrm{bin}}}
       \ln\left(\frac{1+z_{\max}}{1+z_{\min}}\right)
   \right],

for :math:`i=0,\ldots,N_{\mathrm{bin}}`.

For readability, the two configurations with more than 50
bins are shown over a restricted redshift interval.
All bins remain available through the public API.


.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import (
       build_survey_tomography,
       load_survey_config,
   )

   scenario = "powerfull26"

   entries = [
       entry
       for entry in load_survey_config("spherex")["tomography"]
       if entry["scenario"] == scenario
   ]

   fig, axes = plt.subplots(
       int(np.ceil(len(entries) / 2)),
       2,
       figsize=(12, 10),
       squeeze=False,
   )

   for ax, entry in zip(axes.flat, entries):
       result = build_survey_tomography(
           "spherex",
           role="lens",
           scenario=scenario,
           sample=entry["sample"],
       )

       sigma0 = entry["uncertainties"]["scatter_scale"]
       colors = get_colors(result.n_bins)

       keys = list(result.bins)

       if result.n_bins > 50:
           keys = [
               i for i in keys
               if 0.8 <= result.z[np.argmax(result.bins[i])] <= 1.2
           ]

       for i in keys:
           curve = result.bins[i]

           ax.fill_between(
               result.z, 0.0, curve,
               color=colors[i],
               alpha=0.65,
               linewidth=0.0,
           )

           ax.plot(
               result.z, curve,
               color="k",
               linewidth=0.8 if len(keys) > 30 else 1.8,
           )

       ax.axhline(0.0, color="k", linewidth=2.0)

       if result.n_bins > 50:
           ax.set_xlim(0.75, 1.25)
           suffix = " (zoom)"
       else:
           ax.set_xlim(0.0, 4.6)
           suffix = ""

       ax.set_ylim(bottom=0.0)
       ax.set_xlabel(r"$z$")
       ax.set_ylabel(r"Normalized $n_i(z)$")

       ax.set_title(
           rf"$\sigma_0={sigma0:g}$: "
           f"{result.n_bins} bins{suffix}"
       )

   for ax in list(axes.flat)[len(entries):]:
       ax.set_visible(False)

   fig.suptitle(f"SPHEREx {scenario} tomography", fontsize=16)
   fig.tight_layout()
   plt.show()

.. dropdown:: Show PowerFull tomography plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import (
          build_survey_tomography,
          load_survey_config,
      )

      scenario = "powerfull26"

      entries = [
          entry
          for entry in load_survey_config("spherex")["tomography"]
          if entry["scenario"] == scenario
      ]

      fig, axes = plt.subplots(
          int(np.ceil(len(entries) / 2)),
          2,
          figsize=(12, 10),
          squeeze=False,
      )

      for ax, entry in zip(axes.flat, entries):
          result = build_survey_tomography(
              "spherex",
              role="lens",
              scenario=scenario,
              sample=entry["sample"],
          )

          sigma0 = entry["uncertainties"]["scatter_scale"]
          colors = get_colors(result.n_bins)

          keys = list(result.bins)

          if result.n_bins > 50:
              keys = [
                  i for i in keys
                  if 0.8 <= result.z[np.argmax(result.bins[i])] <= 1.2
              ]

          for i in keys:
              curve = result.bins[i]

              ax.fill_between(
                  result.z, 0.0, curve,
                  color=colors[i],
                  alpha=0.65,
                  linewidth=0.0,
              )

              ax.plot(
                  result.z, curve,
                  color="k",
                  linewidth=0.8 if len(keys) > 30 else 1.8,
              )

          ax.axhline(0.0, color="k", linewidth=2.0)

          if result.n_bins > 50:
              ax.set_xlim(0.75, 1.25)
              suffix = " (zoom)"
          else:
              ax.set_xlim(0.0, 4.6)
              suffix = ""

          ax.set_ylim(bottom=0.0)
          ax.set_xlabel(r"$z$")
          ax.set_ylabel(r"Normalized $n_i(z)$")

          ax.set_title(
              rf"$\sigma_0={sigma0:g}$: "
              f"{result.n_bins} bins{suffix}"
          )

      for ax in list(axes.flat)[len(entries):]:
          ax.set_visible(False)

      fig.suptitle(f"SPHEREx {scenario} tomography", fontsize=16)
      fig.tight_layout()
      plt.show()


Custom tomographic binning
--------------------------

The reconstructed parent populations can be divided into
alternative tomographic configurations.

The following examples compare equidistant and equipopulated
true-redshift selections with five bins.

These deterministic examples deliberately disable redshift
measurement uncertainties. They illustrate the underlying
binning schemes rather than official SPHEREx tomography.

Binning in redshift and comoving distance
-----------------------------------------

Tomographic boundaries can also be defined in comoving radial
distance :math:`\chi`.

The transformation preserves population fractions:

.. math::

   n_\chi(\chi)\,\mathrm{d}\chi=n_z(z)\,\mathrm{d}z.

Equidistant binning depends on the coordinate, whereas
equipopulated binning is invariant under a monotonic coordinate
transformation up to numerical accuracy.

The individual bins are not independently normalized in this
example, preserving their relative population contributions.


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

   cfg = load_survey_config("spherex")

   cosmo = ccl.Cosmology(
       **cfg["survey_meta"]["analysis"]["powerfull26"]["cosmology"]
   )

   sample = "sample_3"
   scenario = "powerfull26"
   n_bins = 5
   limits = (0.05, 4.6)

   parent = build_survey_tomography(
       "spherex",
       role="lens",
       scenario=scenario,
       sample=sample,
   )

   z = np.linspace(*limits, 10000)
   nz = np.interp(z, parent.z, parent.nz)

   chi = ccl.comoving_radial_distance(
       cosmo, 1.0 / (1.0 + z)
   )

   nz_chi = nz * np.gradient(z, chi)

   distance_edges = equidistant_chi_edges(
       z, chi, n_bins=n_bins
   )

   population_edges = equal_number_edges(
       chi, nz_chi, n_bins=n_bins
   )

   examples = [
       (
           r"Equidistant in $z$",
           {
               "scheme": "equidistant",
               "range": list(limits),
               "n_bins": n_bins,
           },
       ),
       (
           r"Equipopulated in $z$",
           {
               "scheme": "equal_number",
               "range": list(limits),
               "n_bins": n_bins,
           },
       ),
       (
           r"Equidistant in $\chi$",
           {"edges": distance_edges.tolist()},
       ),
       (
           r"Equipopulated in $\chi$",
           {"edges": np.interp(population_edges, chi, z).tolist()},
       ),
   ]

   fig, axes = plt.subplots(
       2, 2, figsize=(11.5, 8.5),
       sharex=True, sharey=True,
   )

   for ax, (title, bins) in zip(
       axes.flat, examples, strict=True
   ):
       result = build_survey_tomography(
           "spherex",
           role="lens",
           scenario=scenario,
           sample=sample,
           overrides={
               "kind": "deterministic",
               "uncertainties": None,
               "bins": bins,
               "normalize_bins": False,
           },
       )

       colors = get_colors(result.n_bins)

       for (i, curve), color in zip(
           result.bins.items(), colors, strict=True
       ):
           ax.fill_between(
               result.z, 0.0, curve,
               color=color,
               alpha=0.65,
               linewidth=0.0,
               label=f"Bin {i + 1}",
           )

           ax.plot(
               result.z, curve,
               color="k",
               linewidth=1.8,
           )

       ax.plot(
           result.z, result.nz,
           color="k",
           linestyle="--",
           linewidth=1.5,
           label=r"$n(z)$",
       )

       ax.axhline(0.0, color="k", linewidth=2.0)
       ax.set_xlim(0.0, 4.6)
       ax.set_ylim(bottom=0.0)
       ax.set_title(title)

       ax.legend(
           frameon=True,
           framealpha=1.0,
           facecolor="white",
           fontsize=9,
       )

   for ax in axes[-1]:
       ax.set_xlabel(r"$z$")

   for ax in axes[:, 0]:
       ax.set_ylabel(r"$n_i(z)$")

   fig.suptitle("SPHEREx custom tomography", fontsize=16)
   fig.tight_layout()
   plt.show()

.. dropdown:: Show custom redshift and distance binning code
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

      cfg = load_survey_config("spherex")

      cosmo = ccl.Cosmology(
          **cfg["survey_meta"]["analysis"]["powerfull26"]["cosmology"]
      )

      sample = "sample_3"
      scenario = "powerfull26"
      n_bins = 5
      limits = (0.05, 4.6)

      parent = build_survey_tomography(
          "spherex",
          role="lens",
          scenario=scenario,
          sample=sample,
      )

      z = np.linspace(*limits, 10000)
      nz = np.interp(z, parent.z, parent.nz)

      chi = ccl.comoving_radial_distance(
          cosmo, 1.0 / (1.0 + z)
      )

      nz_chi = nz * np.gradient(z, chi)

      distance_edges = equidistant_chi_edges(
          z, chi, n_bins=n_bins
      )

      population_edges = equal_number_edges(
          chi, nz_chi, n_bins=n_bins
      )

      examples = [
          (
              r"Equidistant in $z$",
              {
                  "scheme": "equidistant",
                  "range": list(limits),
                  "n_bins": n_bins,
              },
          ),
          (
              r"Equipopulated in $z$",
              {
                  "scheme": "equal_number",
                  "range": list(limits),
                  "n_bins": n_bins,
              },
          ),
          (
              r"Equidistant in $\chi$",
              {"edges": distance_edges.tolist()},
          ),
          (
              r"Equipopulated in $\chi$",
              {"edges": np.interp(population_edges, chi, z).tolist()},
          ),
      ]

      fig, axes = plt.subplots(
          2, 2, figsize=(11.5, 8.5),
          sharex=True, sharey=True,
      )

      for ax, (title, bins) in zip(
          axes.flat, examples, strict=True
      ):
          result = build_survey_tomography(
              "spherex",
              role="lens",
              scenario=scenario,
              sample=sample,
              overrides={
                  "kind": "deterministic",
                  "uncertainties": None,
                  "bins": bins,
                  "normalize_bins": False,
              },
          )

          colors = get_colors(result.n_bins)

          for (i, curve), color in zip(
              result.bins.items(), colors, strict=True
          ):
              ax.fill_between(
                  result.z, 0.0, curve,
                  color=color,
                  alpha=0.65,
                  linewidth=0.0,
                  label=f"Bin {i + 1}",
              )

              ax.plot(
                  result.z, curve,
                  color="k",
                  linewidth=1.8,
              )

          ax.plot(
              result.z, result.nz,
              color="k",
              linestyle="--",
              linewidth=1.5,
              label=r"$n(z)$",
          )

          ax.axhline(0.0, color="k", linewidth=2.0)
          ax.set_xlim(0.0, 4.6)
          ax.set_ylim(bottom=0.0)
          ax.set_title(title)

          ax.legend(
              frameon=True,
              framealpha=1.0,
              facecolor="white",
              fontsize=9,
          )

      for ax in axes[-1]:
          ax.set_xlabel(r"$z$")

      for ax in axes[:, 0]:
          ax.set_ylabel(r"$n_i(z)$")

      fig.suptitle("SPHEREx custom tomography", fontsize=16)
      fig.tight_layout()
      plt.show()


Survey properties
-----------------

The configurations retain the adopted survey footprint,
redshift precision, number density and selection assumptions.

.. list-table:: Adopted survey footprints
   :header-rows: 1
   :class: binny-table compact-table

   * - Scenario
     - Sky fraction
   * - v28
     - 0.75
   * - Khek24
     - 0.80
   * - PowerFull
     - 0.75

The v28 footprint adopts the forecast sky fraction of
[Dore14]_. The remaining footprints follow [Khek24]_
and [PowerFull26]_, respectively.

Population statistics
---------------------

The forecast parent angular number densities are available
in the survey configuration.

Binny computes the selected population fractions and angular
number densities for the requested tomographic configuration.

.. code-block:: python

   from binny.surveys import survey_population_stats

   stats = survey_population_stats(result)

   print(stats["angular_density_per_bin"])

The selected population may be smaller than the parent
population because of redshift selection losses.


Analysis metadata
-----------------

The reference cosmology and reconstruction assumptions are
available through the survey configuration.

.. code-block:: python

   from pprint import pprint
   from binny.surveys import load_survey_config

   cfg = load_survey_config("spherex")

   pprint(cfg["survey_meta"]["analysis"])
   pprint(cfg["survey_meta"]["footprint"])

The cosmology supplied to the comoving-density model determines
its differential volume weighting.

The stored absolute angular densities correspond to the adopted
reference cosmology. If the cosmology or parent density model
is changed, these angular density normalizations must be
recomputed consistently.

Analysis metadata is retained for downstream applications.

References
----------

.. [Dore14] Doré et al. (2014),
   `Cosmology with the SPHEREx All-Sky Spectral Survey
   <https://arxiv.org/abs/1412.4872>`_.

.. [SPHERExV28] SPHEREx Collaboration,
   `Public forecast products, v28
   <https://github.com/SPHEREx/Public-products>`_.

.. [Khek24] Khek, Gebhardt and Doré (2024),
   `Physical Review D 110, 063524
   <https://doi.org/10.1103/PhysRevD.110.063524>`_
   (`arXiv:2212.05760 <https://arxiv.org/abs/2212.05760>`_).

.. [PowerFull26] PowerFull (2026),
   `arXiv:2608.18334
   <https://arxiv.org/abs/2608.18334>`_.

Additional resources:

* `SPHEREx official website <https://spherex.caltech.edu/>`_.


Data provenance and licensing
-----------------------------

The SPHEREx configurations use original forecast numerical
specifications and independently implemented mathematical
reconstruction prescriptions.

No original SPHEREx catalogues or forecast files are bundled.

The PowerFull software repository is MIT-licensed. Its license
does not automatically extend to the original SPHEREx forecast
data.

Redistribution permission for the numerical specifications
embedded in the survey configuration remains under review.

The original PowerFull parent-distribution calibration was
unavailable. The smooth distributions should therefore be
interpreted as documented forecast reconstructions.
