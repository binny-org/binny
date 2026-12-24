KiDS survey
===========


Binny provides the calibrated source galaxy redshift distributions
from five publicly released KiDS cosmic shear analyses.

The original redshift distributions are extracted from the official
KiDS data products. The full cosmology data vectors, covariance
matrices and FITS products are not distributed with Binny.

The original numerical values are preserved in the extracted tables.
Normalization and custom tomographic binning are performed by Binny.

.. list-table:: Available KiDS source galaxy samples.
   :header-rows: 1
   :widths: 24 17 12 8 14 25
   :class: binny-table compact-table

   * - Release
     - Identifier
     - Calibration
     - Bins
     - Area (deg²)
     - Reference
   * - KiDS-450
     - ``450``
     - DIR
     - 4
     - 360.3
     - :cite:t:`hildebrandt2017`
   * - KiDS+VIKING-450
     - ``kv450``
     - DIR
     - 5
     - 341.3
     - :cite:t:`hildebrandt2020`
   * - KiDS-1000
     - ``1000``
     - SOM
     - 5
     - 777.4
     - :cite:t:`hildebrandt2021`
   * - KiDS-1000 vdB22
     - ``1000_vdb22``
     - SOM
     - 5
     - —
     - :cite:t:`vandenbusch2022`
   * - KiDS-Legacy
     - ``legacy``
     - SOM
     - 6
     - 967.4
     - KiDS-Legacy :cite:p:`wright2025_cosmology`

These presets describe the source samples of the released cosmic
shear analyses.

Available presets
-----------------


.. code-block:: python

   from binny.surveys import list_survey_presets

   presets = list_survey_presets("kids")
   print(presets)

Loading a preset
----------------


The predefined tomographic distributions can be loaded directly
without specifying a parametric redshift distribution or a
photometric redshift uncertainty model.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       "kids",
       year="legacy",
       role="source",
       include_tomo_metadata=True,
       include_survey_metadata=True,
   )

   z = result.z
   nz = result.nz
   bins = result.bins

Each tomographic curve is normalized independently by default.

Redshift calibration
--------------------

The presets use the released weighted direct calibration (DIR)
and self-organising map (SOM) distributions without rerunning
the original calibration pipelines.

The SOM methodology is described in :cite:t:`wright2020`.
The ``1000_vdb22`` preset uses the enhanced KiDS-1000 calibration
of van den Busch et al. (2022).

The original survey archives are documented in
:cite:p:`eso_kids,eso_viking`.

.. dropdown:: Show KiDS YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/kids_survey_specs.yaml
      :language: yaml

Data access and reproducibility
-------------------------------


The original public data products are available from the
`KiDS science data releases
<https://kids.strw.leidenuniv.nl/sciencedata.php>`_.

The archives can also be downloaded directly through Binny:

.. code-block:: python

   from binny.surveys import download_kids_data

   path = download_kids_data(
       "legacy",
       output_dir="data/kids",
   )

Existing downloads are verified against their recorded SHA-256
checksums.

Binny provides command-line tools for downloading the original
archives, extracting the redshift distributions and regenerating
the survey configuration.

.. code-block:: bash

   python -m binny.surveys.scripts.download_kids --release all

The original archive names, archive checksums, selected archive
members and calibration methods are recorded in the distributed
metadata.

Tomographic redshift distributions
----------------------------------

.. plot:: scripts/survey_examples/kids/tomographic_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Python code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/kids/tomographic_distributions.py
      :language: python


The released KiDS redshift distributions extend beyond the
photometric selection boundaries, with some releases tabulated
up to approximately :math:`z=6`.

Binny preserves the full released redshift grid, including its
high-redshift tails. Plotting limits do not modify the underlying
distributions or their normalization.

Parent redshift distributions
-----------------------------


Access the reconstructed parent through ``result.nz``.

Binny uses two reconstruction approaches:

* KiDS-450 and KV450: sum of the released distributions.
* KiDS-1000, vdB22 and Legacy: NGAL-weighted parent proxies.

The released NGAL quantities are not necessarily physical
population weights. Neither reconstruction should be interpreted
as an independently calibrated parent distribution.

The figure compares unit-normalized parent distributions.

.. plot:: scripts/survey_examples/kids/parent_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Python code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/kids/parent_distributions.py
      :language: python


Custom tomographic binning
--------------------------


Use ``overrides`` to construct eight equipopulated bins from
the KiDS-Legacy reconstructed parent.

Deterministic binning operates in true redshift and does not
reproduce the original photometric selection.

See :doc:`/theory/binning/binning_schemes` for available schemes.

.. code-block:: python

   result = build_survey_tomography(
       "kids",
       year="legacy",
       role="source",
       overrides={
           "kind": "deterministic",
           "bins": {
               "scheme": "equal_number",
               "range": [0.025, 3.5],
               "n_bins": 8,
           },
           "normalize_bins": False,
       },
   )

Equidistant and equipopulated tomography
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. plot:: scripts/survey_examples/kids/custom_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Python code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/kids/custom_tomography.py
      :language: python


Supplying population weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~


Supply population weights to replace the default reconstruction
or enable custom binning of releases without default weights.

.. code-block:: python

   def custom_kids(year, weights, n_bins=5):
       return build_survey_tomography(
           "kids",
           year=year,
           role="source",
           overrides={
               "kind": "deterministic",
               "parent_bin_weights": weights,
               "bins": {
                   "scheme": "equal_number",
                   "range": [0.025, 3.5],
                   "n_bins": n_bins,
               },
               "normalize_bins": False,
           },
       )

The weight mapping uses the zero-based indices of the original
released tomographic bins, not the newly constructed bins.

Alternatively, an explicitly supplied parent redshift distribution
can be used through the ``nz`` override.

Survey properties
-----------------


The survey configurations retain observational and calibration
metadata where these are available from the released data products
or corresponding publications.

.. code-block:: python

   from pprint import pprint

   result = build_survey_tomography(
       "kids",
       year="legacy",
       role="source",
       include_survey_metadata=True,
   )

   pprint(result.spec["sample_properties"])

Effective number density and ellipticity dispersion
---------------------------------------------------


The KiDS source presets contain per-bin ellipticity dispersions
for all five releases.

Published shape statistics and original FITS header values are
stored separately, following the same convention as the DES
presets.

.. list-table:: Tomographic ellipticity dispersions.
   :header-rows: 1
   :widths: 24 36 40
   :class: binny-table compact-table

   * - Release
     - Published dispersion
     - Released FITS dispersion
   * - KiDS-450
     - 0.293, 0.287, 0.279, 0.288
     - —
   * - KiDS+VIKING-450
     - 0.276, 0.269, 0.290, 0.281, 0.294
     - —
   * - KiDS-1000
     - 0.270, 0.258, 0.273, 0.254, 0.270
     - 0.26962, 0.25788, 0.27259, 0.25394, 0.27027
   * - KiDS-1000 vdB22
     - —
     - 0.27154, 0.26130, 0.27405, 0.25724, 0.27041
   * - KiDS-Legacy
     - 0.280, 0.270, 0.290, 0.260, 0.280, 0.300
     - 0.27717, 0.27156, 0.28991, 0.26186, 0.28017, 0.30018

The values in each row follow the original tomographic bin
ordering. Numerical values are rounded for presentation only;
the original precision is retained in the survey configuration.

The original FITS ``SIG_E`` and ``NGAL`` quantities retain
their released precision and data-product-specific conventions.

The quantities can be accessed directly from the preset metadata.

.. code-block:: python

   properties = result.spec["sample_properties"]

   published = properties.get("published_shape_statistics", {})
   released = properties.get("released_ellipticity_dispersion", {})

   sigma_e_published = (
       published.get("ellipticity_dispersion", {}).get("per_bin")
   )

   sigma_e_released = released.get("per_bin")

   print(sigma_e_published)
   print(sigma_e_released)

Use ellipticity dispersions and effective number densities
from compatible statistical conventions and galaxy samples.

The KiDS-1000 and KiDS-Legacy metadata use the effective number
density convention of :cite:t:`joachimi2021` (equation C.12),
with the KiDS-Legacy ellipticity dispersion following equation C.9.

References
----------


* KiDS-Legacy redshift calibration :cite:p:`wright2025_redshifts`.
* `Official KiDS science data releases
  <https://kids.strw.leidenuniv.nl/sciencedata.php>`_.

Data provenance and licensing
-----------------------------

The KiDS redshift distributions originate from the public
KiDS cosmic shear data releases and retain their CC BY 4.0
license. Users should include the acknowledgment appropriate
to the original release.

* :download:`Detailed data provenance <../../../src/binny/surveys/data/kids/README.md>`.
* :download:`Data licensing and redistribution <../../../src/binny/surveys/data/kids/LICENSING.md>`.
* :download:`Required acknowledgments <../../../src/binny/surveys/data/kids/ACKNOWLEDGMENTS.md>`.
