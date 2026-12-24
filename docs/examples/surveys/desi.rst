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

.. plot:: scripts/survey_examples/desi/parent_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show DESI plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/desi/parent_distributions.py
      :language: python


Custom tomographic binning
--------------------------

Use ``overrides`` to change the default spectroscopic binning:

.. code-block:: python

   custom = build_survey_tomography(
       "desi",
       sample="lrg_sgc",
       overrides={
           "bins": {
               "scheme": "equipopulated",
               "n_bins": 4,
               "range": [0.4, 1.1],
           },
           "normalize_bins": False,
       },
   )

The figure compares redshift and comoving-distance binning using
the fiducial PyCCL cosmology (:cite:p:`chisari2019`).

See :doc:`/theory/binning/binning_schemes` for the underlying methods.

.. plot:: scripts/survey_examples/desi/custom_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show binning comparison code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/desi/custom_tomography.py
      :language: python


The bin counts and reference cosmology are illustrative choices,
rather than official DESI analysis configurations.

Equipopulated tomography across DESI tracers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following example applies equipopulated binning to all six
NGC tracer distributions.

.. plot:: scripts/survey_examples/desi/tracer_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show DESI tracer tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/desi/tracer_tomography.py
      :language: python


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

Arbitrary boundaries remain supported for constructing
tomographic redshift distributions.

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

Nominal and effective areas are read from the original DESI
table headers. Weighted angular densities use the nominal area
and are not independently measured effective shot-noise densities.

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

Binny aggregates weighted counts and comoving volumes directly
from the native tables and calculates densities from their ratio,
rather than integrating the interpolated redshift distributions.

Exact aggregation requires native-aligned bin boundaries and
unmodified spectroscopic selection.

Data provenance and licensing
-----------------------------

The DESI distributions retain the original DR1 LSS catalogue
filenames and numerical contents. The data are licensed under
CC BY 4.0 and should be attributed to the DESI Collaboration.

* :download:`Detailed data provenance <../../../src/binny/surveys/data/desi/README.md>`.
* :download:`Data licensing and redistribution <../../../src/binny/surveys/data/desi/LICENSING.md>`.
