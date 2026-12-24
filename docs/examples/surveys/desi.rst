DESI survey
===========

Binny provides spectroscopic redshift distributions from the
Dark Energy Spectroscopic Instrument (DESI), using the official
Data Release 1 (DR1) :cite:p:`desi_dr1` large-scale structure
(LSS) catalogues :cite:p:`ross2025`, version v1.5.

The distributions cover six tracer selections in both the North
Galactic Cap (NGC) and South Galactic Cap (SGC).

Available presets
-----------------

.. list-table:: DESI DR1 (catalogue v1.5)
   :header-rows: 1
   :widths: 25 33 16 26
   :class: binny-table compact-table

   * - Tracer
     - Description
     - Redshift
     - Sample
   * - BGS_ANY
     - Bright Galaxy Survey (BGS)
     - 0.01–0.50
     - ``bgs_any``
   * - BGS_BRIGHT
     - Bright BGS sample
     - 0.01–0.50
     - ``bgs_bright``
   * - BGS_BRIGHT-21.5
     - Luminosity-selected BGS
     - 0.10–0.40
     - ``bgs_bright_21p5``
   * - ELG_LOPnotqso
     - Emission Line Galaxies (ELGs)
     - 0.80–1.60
     - ``elg``
   * - LRG
     - Luminous Red Galaxies (LRGs)
     - 0.40–1.10
     - ``lrg``
   * - QSO
     - Quasi-stellar objects (QSOs)
     - 0.80–3.50
     - ``qso``

.. container:: desi-table-note

   **NGC:** North Galactic Cap; **SGC:** South Galactic Cap.
   Each tracer is available in both regions. Append ``_ngc`` or
   ``_sgc`` to the sample identifier.
   Redshift ranges describe the native tables, not recommended
   analysis cuts. Tracer selections may overlap.

.. dropdown:: Packaged DESI datasets (12 files)
   :animate: fade-in-slide-down

   Original DESI catalogue filenames are preserved.

   * ``dr1/v1.5/BGS_ANY_NGC_nz.txt``
   * ``dr1/v1.5/BGS_ANY_SGC_nz.txt``
   * ``dr1/v1.5/BGS_BRIGHT-21.5_NGC_nz.txt``
   * ``dr1/v1.5/BGS_BRIGHT-21.5_SGC_nz.txt``
   * ``dr1/v1.5/BGS_BRIGHT_NGC_nz.txt``
   * ``dr1/v1.5/BGS_BRIGHT_SGC_nz.txt``
   * ``dr1/v1.5/ELG_LOPnotqso_NGC_nz.txt``
   * ``dr1/v1.5/ELG_LOPnotqso_SGC_nz.txt``
   * ``dr1/v1.5/LRG_NGC_nz.txt``
   * ``dr1/v1.5/LRG_SGC_nz.txt``
   * ``dr1/v1.5/QSO_NGC_nz.txt``
   * ``dr1/v1.5/QSO_SGC_nz.txt``

.. dropdown:: Show DESI YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/desi_survey_specs.yaml
      :language: yaml
      :caption: DESI survey configuration

Loading a preset
----------------

The packaged presets can be used without downloading additional data.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   lens = build_survey_tomography(
       "desi",
       sample="lrg_sgc",
       include_tomo_metadata=True,
       include_survey_metadata=True,
   )

   z = lens.z
   nz = lens.nz
   bins = lens.bins

Each preset defaults to one spectroscopic bin covering the native
redshift interval of the corresponding table.

The parent redshift distribution is constructed by interpolating the
tabulated weighted counts at their redshift centres and normalizing
the resulting curve. The native tables have uniform redshift-bin
widths within each sample.

Data access and reproducibility
-------------------------------

The public downloader retrieves the original DESI table and verifies
its SHA-256 checksum.

.. code-block:: python

   from binny.surveys import download_desi_nz

   path = download_desi_nz(
       tracer="LRG",
       region="SGC",
       release="dr1",
       version="v1.5",
       output_dir="data",
   )

All supported tables can also be downloaded from the command line:

.. code-block:: bash

   python -m binny.surveys.scripts.download_desi \
       --all --output-dir data

Parent redshift distributions
-----------------------------

The following figure shows the interpolated, normalized redshift
distributions for all twelve DESI DR1 samples using the Binny
survey presets.

.. plot::
   :include-source: False
   :width: 900

   """Visualize the official DESI DR1 redshift distributions."""

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography, load_survey_config

   entries = load_survey_config("desi")["tomography"]

   tracers = list(dict.fromkeys(entry["sample_properties"]["tracer"] for entry in entries))

   regions = ("NGC", "SGC")
   colors = get_colors(len(tracers))

   fig, axes = plt.subplots(
       len(tracers),
       len(regions),
       figsize=(11.5, 3.0 * len(tracers)),
       squeeze=False,
   )

   for i, (tracer, color) in enumerate(zip(tracers, colors, strict=True)):
       for j, region in enumerate(regions):
           ax = axes[i, j]

           entry = next(
               entry
               for entry in entries
               if entry["sample_properties"]["tracer"] == tracer
               and entry["sample_properties"]["region"] == region
           )

           result = build_survey_tomography(
               "desi",
               sample=entry["sample"],
           )

           z = result.z
           curve = np.asarray(result.nz, dtype=float)

           ax.fill_between(
               z,
               0.0,
               curve,
               color=color,
               alpha=0.65,
               linewidth=0.0,
               zorder=10,
           )

           ax.plot(
               z,
               curve,
               color="k",
               linewidth=1.8,
               zorder=20,
           )

           ax.plot(
               z,
               np.zeros_like(z),
               color="k",
               linewidth=2.0,
               zorder=1000,
           )

           z_min, z_max = entry["bins"]["edges"]
           padding = 0.05 * (z_max - z_min)

           ax.set_xlim(z_min - padding, z_max + padding)
           ax.set_ylim(bottom=0.0)
           ax.set_title(f"{tracer} — {region}")
           ax.set_xlabel("Redshift $z$")

           if j == 0:
               ax.set_ylabel(r"Normalized $n(z)$")

   plt.suptitle("DESI DR1 redshift distributions", fontsize=16)
   plt.tight_layout(rect=(0, 0, 1, 0.97))

.. dropdown:: Show DESI plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      """Visualize the official DESI DR1 redshift distributions."""

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography, load_survey_config

      entries = load_survey_config("desi")["tomography"]

      tracers = list(dict.fromkeys(entry["sample_properties"]["tracer"] for entry in entries))

      regions = ("NGC", "SGC")
      colors = get_colors(len(tracers))

      fig, axes = plt.subplots(
          len(tracers),
          len(regions),
          figsize=(11.5, 3.0 * len(tracers)),
          squeeze=False,
      )

      for i, (tracer, color) in enumerate(zip(tracers, colors, strict=True)):
          for j, region in enumerate(regions):
              ax = axes[i, j]

              entry = next(
                  entry
                  for entry in entries
                  if entry["sample_properties"]["tracer"] == tracer
                  and entry["sample_properties"]["region"] == region
              )

              result = build_survey_tomography(
                  "desi",
                  sample=entry["sample"],
              )

              z = result.z
              curve = np.asarray(result.nz, dtype=float)

              ax.fill_between(
                  z,
                  0.0,
                  curve,
                  color=color,
                  alpha=0.65,
                  linewidth=0.0,
                  zorder=10,
              )

              ax.plot(
                  z,
                  curve,
                  color="k",
                  linewidth=1.8,
                  zorder=20,
              )

              ax.plot(
                  z,
                  np.zeros_like(z),
                  color="k",
                  linewidth=2.0,
                  zorder=1000,
              )

              z_min, z_max = entry["bins"]["edges"]
              padding = 0.05 * (z_max - z_min)

              ax.set_xlim(z_min - padding, z_max + padding)
              ax.set_ylim(bottom=0.0)
              ax.set_title(f"{tracer} — {region}")
              ax.set_xlabel("Redshift $z$")

              if j == 0:
                  ax.set_ylabel(r"Normalized $n(z)$")

      plt.suptitle("DESI DR1 redshift distributions", fontsize=16)
      plt.tight_layout(rect=(0, 0, 1, 0.97))

Custom tomographic binning
--------------------------

The DESI spectroscopic redshift distributions can be divided into
tomographic bins defined in redshift :math:`z` or comoving radial
distance :math:`\chi`.
Here we use the DESI DR1 LRG sample in the SGC.

Comoving distances are calculated using the fiducial flat
:math:`\Lambda\mathrm{CDM}` cosmology provided by the Python
Core Cosmology Library (PyCCL) :cite:p:`chisari2019`.

Equal-width binning depends on the chosen coordinate.
Equipopulated binning preserves galaxy population fractions
under a monotonic coordinate transformation, provided that

.. math::

   n_\chi(\chi)\,\mathrm{d}\chi = n_z(z)\,\mathrm{d}z.

Consequently, equipopulated binning in :math:`z` and
:math:`\chi` yields equivalent galaxy selections up to numerical
integration and interpolation accuracy.

All panels display the resulting distributions as functions of
redshift. Individual bins are not independently normalized,
preserving their relative population fractions.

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

   sample = "lrg_sgc"

   parent = build_survey_tomography(
       "desi",
       sample=sample,
   )

   z_min, z_max = parent.spec["bins"]["edges"]

   cosmo = ccl.CosmologyVanillaLCDM()

   z_fine = np.linspace(z_min, z_max, 10000)
   nz_fine = np.interp(z_fine, parent.z, parent.nz)

   a = 1.0 / (1.0 + z_fine)
   chi = ccl.comoving_radial_distance(cosmo, a)

   dz_dchi = np.gradient(z_fine, chi)
   nz_chi = nz_fine * dz_dchi

   equal_chi_edges = equidistant_chi_edges(
       z_fine,
       chi,
       n_bins=3,
   )

   population_chi_edges = equal_number_edges(
       chi,
       nz_chi,
       n_bins=3,
   )

   population_z_edges = np.interp(
       population_chi_edges,
       chi,
       z_fine,
   )

   examples = [
       (r"Equidistant in $z$", {"scheme": "equidistant", "n_bins": 3}),
       (r"Equipopulated in $z$", {"scheme": "equipopulated", "n_bins": 3}),
       (r"Equidistant in $z$", {"scheme": "equidistant", "n_bins": 4}),
       (r"Equipopulated in $z$", {"scheme": "equipopulated", "n_bins": 6}),
       (r"Equidistant in $\chi$", {"edges": equal_chi_edges.tolist()}),
       (r"Equipopulated in $\chi$", {"edges": population_z_edges.tolist()}),
   ]

   fig, axes = plt.subplots(
       3, 2,
       figsize=(11.5, 12.0),
       sharex=True,
       sharey=True,
   )

   for ax, (title, bins) in zip(
       axes.flat, examples, strict=True
   ):
       if "scheme" in bins:
           bins = {**bins, "range": [z_min, z_max]}

       result = build_survey_tomography(
           "desi",
           sample=sample,
           overrides={
               "bins": bins,
               "normalize_bins": False,
           },
       )

       n_bins = result.n_bins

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
           parent.z,
           parent.nz,
           color="k",
           linestyle="--",
           linewidth=1.5,
           label="Parent distribution",
           zorder=30,
       )

       ax.plot(
           parent.z,
           np.zeros_like(parent.z),
           color="k",
           linewidth=2.0,
           zorder=1000,
       )

       padding = 0.05 * (z_max - z_min)

       ax.set_xlim(z_min - padding, z_max + padding)
       ax.set_ylim(bottom=0.0)
       ax.set_title(f"{title}: {n_bins} bins")
       legend = ax.legend(frameon=True, fontsize=9, loc="upper left", framealpha=1.0, facecolor="white")
       legend.set_zorder(10000)

   for ax in axes[-1]:
       ax.set_xlabel("Redshift $z$")

   for ax in axes[:, 0]:
       ax.set_ylabel(r"$n_i(z)$")

   fig.suptitle(
       "DESI DR1 LRG SGC: spectroscopic tomography",
       fontsize=16,
   )

   plt.tight_layout()

.. dropdown:: Show binning comparison code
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

      sample = "lrg_sgc"

      parent = build_survey_tomography(
          "desi",
          sample=sample,
      )

      z_min, z_max = parent.spec["bins"]["edges"]

      cosmo = ccl.CosmologyVanillaLCDM()

      z_fine = np.linspace(z_min, z_max, 10000)
      nz_fine = np.interp(z_fine, parent.z, parent.nz)

      a = 1.0 / (1.0 + z_fine)
      chi = ccl.comoving_radial_distance(cosmo, a)

      dz_dchi = np.gradient(z_fine, chi)
      nz_chi = nz_fine * dz_dchi

      equal_chi_edges = equidistant_chi_edges(
          z_fine,
          chi,
          n_bins=3,
      )

      population_chi_edges = equal_number_edges(
          chi,
          nz_chi,
          n_bins=3,
      )

      population_z_edges = np.interp(
          population_chi_edges,
          chi,
          z_fine,
      )

      examples = [
          (r"Equidistant in $z$", {"scheme": "equidistant", "n_bins": 3}),
          (r"Equipopulated in $z$", {"scheme": "equipopulated", "n_bins": 3}),
          (r"Equidistant in $z$", {"scheme": "equidistant", "n_bins": 4}),
          (r"Equipopulated in $z$", {"scheme": "equipopulated", "n_bins": 6}),
          (r"Equidistant in $\chi$", {"edges": equal_chi_edges.tolist()}),
          (r"Equipopulated in $\chi$", {"edges": population_z_edges.tolist()}),
      ]

      fig, axes = plt.subplots(
          3, 2,
          figsize=(11.5, 12.0),
          sharex=True,
          sharey=True,
      )

      for ax, (title, bins) in zip(
          axes.flat, examples, strict=True
      ):
          if "scheme" in bins:
              bins = {**bins, "range": [z_min, z_max]}

          result = build_survey_tomography(
              "desi",
              sample=sample,
              overrides={
                  "bins": bins,
                  "normalize_bins": False,
              },
          )

          n_bins = result.n_bins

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
              parent.z,
              parent.nz,
              color="k",
              linestyle="--",
              linewidth=1.5,
              label="Parent distribution",
              zorder=30,
          )

          ax.plot(
              parent.z,
              np.zeros_like(parent.z),
              color="k",
              linewidth=2.0,
              zorder=1000,
          )

          padding = 0.05 * (z_max - z_min)

          ax.set_xlim(z_min - padding, z_max + padding)
          ax.set_ylim(bottom=0.0)
          ax.set_title(f"{title}: {n_bins} bins")
          legend = ax.legend(frameon=True, fontsize=9, loc="upper left", framealpha=1.0, facecolor="white")
          legend.set_zorder(10000)

      for ax in axes[-1]:
          ax.set_xlabel("Redshift $z$")

      for ax in axes[:, 0]:
          ax.set_ylabel(r"$n_i(z)$")

      fig.suptitle(
          "DESI DR1 LRG SGC: spectroscopic tomography",
          fontsize=16,
      )

      plt.tight_layout()

The bin counts and reference cosmology are illustrative choices,
rather than official DESI analysis configurations.

Equipopulated tomography across DESI tracers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same binning machinery can be applied to any DESI tracer.
Here we construct equipopulated tomographic bins in redshift
:math:`z` for all six tracer selections, using the NGC distributions
for illustration.

.. plot::
   :include-source: False
   :width: 900

   import matplotlib.pyplot as plt
   import numpy as np

   from binny.style import get_colors
   from binny.surveys import build_survey_tomography

   samples = {
       "bgs_any": 3,
       "bgs_bright": 3,
       "bgs_bright_21p5": 2,
       "elg": 4,
       "lrg": 4,
       "qso": 4,
   }

   fig, axes = plt.subplots(
       3, 2,
       figsize=(11.5, 10.0),
   )

   for ax, (sample, n_bins) in zip(
       axes.flat, samples.items(), strict=True
   ):
       parent = build_survey_tomography(
           "desi",
           sample=f"{sample}_ngc",
       )

       z_min, z_max = parent.spec["bins"]["edges"]

       result = build_survey_tomography(
           "desi",
           sample=f"{sample}_ngc",
           overrides={
               "bins": {
                   "scheme": "equipopulated",
                   "n_bins": n_bins,
                   "range": [z_min, z_max],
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
           parent.z,
           parent.nz,
           color="k",
           linestyle="--",
           linewidth=1.5,
           zorder=30,
       )

       ax.plot(
           parent.z,
           np.zeros_like(parent.z),
           color="k",
           linewidth=2.0,
           zorder=1000,
       )

       padding = 0.05 * (z_max - z_min)

       tracer = parent.spec["sample_properties"]["tracer"]

       ax.set_xlim(z_min - padding, z_max + padding)
       ax.set_ylim(bottom=0.0)
       ax.set_title(f"{tracer}: {n_bins} equipopulated bins")
       ax.set_xlabel("Redshift $z$")
       ax.set_ylabel(r"$n_i(z)$")
       legend = ax.legend(frameon=True, fontsize=9, loc="upper left", framealpha=1.0, facecolor="white")
       legend.set_zorder(10000)

   fig.suptitle(r"DESI DR1: equipopulated binning in $z$", fontsize=16)
   plt.tight_layout()

.. dropdown:: Show DESI tracer tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      import matplotlib.pyplot as plt
      import numpy as np

      from binny.style import get_colors
      from binny.surveys import build_survey_tomography

      samples = {
          "bgs_any": 3,
          "bgs_bright": 3,
          "bgs_bright_21p5": 2,
          "elg": 4,
          "lrg": 4,
          "qso": 4,
      }

      fig, axes = plt.subplots(
          3, 2,
          figsize=(11.5, 10.0),
      )

      for ax, (sample, n_bins) in zip(
          axes.flat, samples.items(), strict=True
      ):
          parent = build_survey_tomography(
              "desi",
              sample=f"{sample}_ngc",
          )

          z_min, z_max = parent.spec["bins"]["edges"]

          result = build_survey_tomography(
              "desi",
              sample=f"{sample}_ngc",
              overrides={
                  "bins": {
                      "scheme": "equipopulated",
                      "n_bins": n_bins,
                      "range": [z_min, z_max],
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
              parent.z,
              parent.nz,
              color="k",
              linestyle="--",
              linewidth=1.5,
              zorder=30,
          )

          ax.plot(
              parent.z,
              np.zeros_like(parent.z),
              color="k",
              linewidth=2.0,
              zorder=1000,
          )

          padding = 0.05 * (z_max - z_min)

          tracer = parent.spec["sample_properties"]["tracer"]

          ax.set_xlim(z_min - padding, z_max + padding)
          ax.set_ylim(bottom=0.0)
          ax.set_title(f"{tracer}: {n_bins} equipopulated bins")
          ax.set_xlabel("Redshift $z$")
          ax.set_ylabel(r"$n_i(z)$")
          legend = ax.legend(frameon=True, fontsize=9, loc="upper left", framealpha=1.0, facecolor="white")
          legend.set_zorder(10000)

      fig.suptitle(r"DESI DR1: equipopulated binning in $z$", fontsize=16)
      plt.tight_layout()

The number of bins is chosen for illustration and does not represent
an official DESI tomographic configuration. Equipopulated boundaries
are calculated from the interpolated parent distribution.

Custom tomography with population metadata
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For exact population statistics from the native DESI tables,
choose boundaries that coincide with the original redshift-bin
boundaries.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   lens = build_survey_tomography(
       "desi",
       sample="lrg_sgc",
       overrides={
           "bins": {"edges": [0.4, 0.6, 0.8, 1.1]},
       },
       include_tomo_metadata=True,
       include_survey_metadata=True,
   )

Arbitrary boundaries can be used to construct interpolated
tomographic distributions. However, exact aggregation of the
original weighted counts and comoving volumes requires
native-aligned boundaries.

Survey properties
-----------------

The sample properties are available directly from the tomography result.

.. code-block:: python

   properties = lens.spec["sample_properties"]

   print(properties["survey_area_deg2"])
   print(properties["effective_area_deg2"])
   print(properties["f_sky"])
   print(properties["f_sky_effective"])
   print(properties["total_weighted_count"])
   print(properties["mean_comoving_density_h3_mpc3"])

The nominal and effective survey areas are taken directly from the
original DESI table headers.

The sky fractions are calculated from the corresponding areas.
Total weighted counts and comoving volumes are obtained by summing
the native table columns. The mean comoving number density is their
ratio.

The weighted angular densities are calculated using the nominal
survey area. They should not be interpreted as independently
measured effective shot-noise densities.

Binny does not impose a galaxy bias, shot-noise prescription,
multipole range or analysis-specific scale cuts on these presets.

Population statistics
---------------------

The original tables contain weighted galaxy counts, comoving volumes
and comoving number densities.

.. code-block:: python

   from binny.surveys import survey_population_stats

   population = survey_population_stats(lens)

   print(population["total_count_per_bin"])
   print(population["volume_per_bin"])
   print(population["comoving_density_per_bin"])

Counts and volumes are summed over the corresponding native intervals.
Comoving densities are calculated from their ratio.

This aggregation requires the requested redshift boundaries to align
with the native table boundaries and assumes unmodified spectroscopic
selection.

Population statistics are obtained from the original tables rather
than from numerical integration of the interpolated redshift curves.

Data provenance and licensing
-----------------------------

The DESI distributions retain the original DR1 LSS catalogue
filenames and numerical contents. The data are licensed under
CC BY 4.0 and should be attributed to the DESI Collaboration.

* :download:`Detailed data provenance <../../../src/binny/surveys/data/desi/README.md>`.
* :download:`Data licensing and redistribution <../../../src/binny/surveys/data/desi/LICENSING.md>`.
