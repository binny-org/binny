HSC survey
==========

Binny provides the released tomographic redshift distributions
from the Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP),
including Year 1 and Year 3 cosmic shear source samples and
the spectroscopic lens samples used in the HSC Year 3 joint
cosmological analysis with SDSS/BOSS.

The original numerical values and redshift grids are preserved.
Normalization and custom tomographic binning are performed
separately by Binny.

.. list-table:: Available HSC galaxy samples.
   :header-rows: 1
   :widths: 22 10 12 8 13 35
   :class: binny-table compact-table

   * - Sample
     - Year
     - Role
     - Bins
     - Area (deg²)
     - Reference
   * - HSC Y1
     - ``y1``
     - Source
     - 4
     - 136.9
     - :cite:t:`hamana2020`
   * - HSC Y3
     - ``y3``
     - Source
     - 4
     - 416.97
     - :cite:t:`li2023`
   * - HSC Y3 SDSS-BOSS
     - ``y3``
     - Lens
     - 3
     - —
     - :cite:t:`zhang2025_cosmology`

The quoted source survey areas correspond to the respective
cosmic shear analyses. The HSC source footprint should not
be interpreted as the footprint of the SDSS/BOSS lens sample.

Available presets
-----------------

.. code-block:: python

   from pprint import pprint
   from binny.surveys import list_survey_presets

   pprint(list_survey_presets("hsc"))

Loading a preset
----------------

The released distributions can be loaded directly without
specifying a parametric redshift distribution or photometric
redshift uncertainty model.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   result = build_survey_tomography(
       "hsc",
       year="y3",
       role="source",
       include_tomo_metadata=True,
       include_survey_metadata=True,
   )

   z = result.z
   nz = result.nz
   bins = result.bins

Each tomographic distribution is normalized independently
by default.

Redshift calibration
--------------------

The Y1 source distributions use Ephor AB with COSMOS reweighting.
The Y3 source distributions use DNNz with photometric and
clustering redshift calibration. The Y3 lens distributions are
released spectroscopic galaxy-count histograms.

Binny uses these calibrated distributions directly without
rerunning the original calibration pipelines.

Tomographic sample selection
----------------------------

Both source samples use the original photometric selection
edges ``[0.3, 0.6, 0.9, 1.2, 1.5]``. These are not the
support boundaries of the calibrated true-redshift distributions.

The spectroscopic lens sample comprises three distinct
SDSS/BOSS galaxy populations.

.. list-table:: Spectroscopic lens selection.
   :header-rows: 1
   :class: binny-table compact-table

   * - Sample
     - Redshift interval
     - Absolute magnitude upper limit
   * - LOWZ
     - 0.15–0.35
     - -21.5
   * - CMASS1
     - 0.43–0.55
     - -21.9
   * - CMASS2
     - 0.55–0.70
     - -22.2

The absolute magnitude limits are expressed in
:math:`M_i - 5\log_{10}(h)`.

The original lens selection contains a gap between the
LOWZ and CMASS samples.

.. dropdown:: Show HSC YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/hsc_survey_specs.yaml
      :language: yaml

Data access and reproducibility
-------------------------------

The HSC Year 1 source distributions originate from the
`corrected cosmic shear data release
<https://sci.nao.ac.jp/MEMBER/hamana/HSC16aCSTPCFbugfix/>`_.

The HSC Year 3 source and lens distributions are extracted from
the publicly accessible
`HSC Year 3 tomographic data-sharing repository
<https://github.com/ztq1996/hscy3-data-sharing>`_
associated with Zhang et al. (2025).

The original products can be downloaded through Binny:

.. code-block:: python

   from binny.surveys import download_hsc_data

   path = download_hsc_data(
       "y3",
       output_dir="data/hsc",
   )

Alternatively, the command-line interface downloads both releases:

.. code-block:: bash

   python -m binny.surveys.scripts.download_hsc --release all

Existing downloads are verified against their recorded SHA-256
checksums.

The original file names, download locations, checksums and
selected FITS extensions are retained in the survey metadata.

The full cosmological data vectors, covariance matrices and
original FITS products are not distributed with Binny.

Tomographic redshift distributions
----------------------------------

.. plot:: scripts/survey_examples/hsc/tomographic_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show released tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/hsc/tomographic_distributions.py
      :language: python


The HSC Year 1 source distributions extend to approximately
:math:`z=6`, while the Year 3 source distributions extend to
:math:`z=4`.

The complete released grids are retained. Plotting limits do
not truncate or otherwise modify the underlying distributions.

Parent redshift distributions
-----------------------------

Access the reconstructed parent through ``result.nz``.

Binny reconstructs the Y3 spectroscopic lens parent using
the released galaxy counts.

For Y1 and Y3 sources, the appropriate population weights are
unavailable. The default parent is therefore a sum proxy of
the original released distributions, not an independently
calibrated parent population.

Effective number densities are not substitutes for the missing
population weights.

The figure compares unit-normalized parent distributions.

.. plot:: scripts/survey_examples/hsc/parent_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show parent distribution code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/hsc/parent_distributions.py
      :language: python


Custom tomographic binning
--------------------------

Custom source tomography
~~~~~~~~~~~~~~~~~~~~~~~~

The figure uses illustrative equal population weights.
The custom bins operate in true redshift rather than reproducing
the original photometric selection.

.. plot:: scripts/survey_examples/hsc/custom_source_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show custom source tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/hsc/custom_source_tomography.py
      :language: python


Custom spectroscopic lens tomography
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Construct six equipopulated bins from the count-weighted
SDSS/BOSS parent:

.. code-block:: python

   result = build_survey_tomography(
       "hsc",
       year="y3",
       role="lens",
       overrides={
           "kind": "deterministic",
           "bins": {
               "scheme": "equal_number",
               "range": [0.11, 0.74],
               "n_bins": 6,
           },
           "normalize_bins": False,
       },
   )

These custom bins do not reproduce the original LOWZ and
CMASS sample definitions.

With ``normalize_bins=False``, the tomographic curves retain
their relative population contributions.

Equidistant and equipopulated lens bins
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. plot:: scripts/survey_examples/hsc/custom_lens_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show custom lens tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/hsc/custom_lens_tomography.py
      :language: python


Supplying source population weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Custom binning of the HSC source samples requires explicitly
supplied population weights or an independent parent redshift
distribution.

.. code-block:: python

   def custom_hsc_source(year, weights, n_bins=6):
       return build_survey_tomography(
           "hsc",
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

The weights use the zero-based indices of the original
released tomographic bins.

The user must supply weights appropriate to the population
being reconstructed. Alternatively, an independently
calibrated parent distribution can be supplied through
the ``nz`` override.

Binning in redshift and comoving distance
-----------------------------------------

Compare redshift and comoving-distance binning using the
fiducial PyCCL cosmology.

The source examples use illustrative equal population weights;
the lens example uses released galaxy counts.

See :doc:`/theory/binning/binning_schemes` for the underlying methods.

.. plot:: scripts/survey_examples/hsc/distance_binning.py
   :include-source: False
   :width: 900

.. dropdown:: Show redshift and comoving-distance binning code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/hsc/distance_binning.py
      :language: python


Survey properties
-----------------

The available observational and calibration properties
are retained in the survey configuration.

.. code-block:: python

   from pprint import pprint

   result = build_survey_tomography(
       "hsc",
       year="y3",
       role="source",
       include_survey_metadata=True,
   )

   pprint(result.spec["sample_properties"])

Effective number density
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Published source effective number densities.
   :header-rows: 1
   :class: binny-table compact-table

   * - Sample
     - Per-bin density (arcmin⁻²)
     - Total (arcmin⁻²)
   * - HSC Y1
     - 6.1, 6.1, 4.6, 2.7
     - 19.5
   * - HSC Y3
     - 3.77, 5.07, 4.00, 2.12
     - 14.96

The HSC Year 1 total is the sum of the published rounded
per-bin densities.

The HSC Year 3 analysis additionally reports an effective
per-component shear dispersion of 0.236.

This quantity is stored separately from intrinsic
ellipticity dispersion. The two quantities should not
be interpreted as interchangeable.

Spectroscopic lens population
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Released SDSS/BOSS lens population statistics.
   :header-rows: 1
   :class: binny-table compact-table

   * - Sample
     - Galaxy count
     - Approximate comoving density (h³ Mpc⁻³)
   * - LOWZ
     - 119978
     - 1.8e-4
   * - CMASS1
     - 89980
     - 7.4e-5
   * - CMASS2
     - 91279
     - 4.5e-5

The released lens sample contains 301237 galaxies.

The galaxy counts are obtained from the original FITS
headers and agree with the sums of the corresponding
released redshift histograms.

Analysis metadata
-----------------

The configuration retains published Y3 scale cuts and
galaxy-galaxy lensing exclusions for LOWZ–source-bin-1 and
CMASS1–source-bin-1, using the original one-based bin numbering.

See :doc:`/examples/surveys/index` for optional analysis metadata.

References
----------

* HSC Year 3 Fourier-space cosmic shear :cite:p:`dalal2023`.
* HSC Year 3 tomographic 2x2pt analysis :cite:p:`zhang2025_modelling`.
* `HSC Year 3 official data release
  <https://hsc-release.mtk.nao.ac.jp/doc/index.php/s19a-shape-catalog-pdr3/>`_.
* `HSC Year 3 tomographic data-sharing repository
  <https://github.com/ztq1996/hscy3-data-sharing>`_.
* `CosmoSIS Standard Library
  <https://github.com/joezuntz/cosmosis-standard-library>`_.

Data provenance and licensing
-----------------------------

The HSC distributions originate from the publicly available
HSC cosmology data products. The Y3 source distributions were
independently cross-validated against the CosmoSIS Standard
Library :cite:p:`zuntz2015` and found to be numerically identical.
Explicit redistribution permission has not been independently
established.

* :download:`Detailed data provenance <../../../src/binny/surveys/data/hsc/README.md>`.
* :download:`Data licensing and redistribution <../../../src/binny/surveys/data/hsc/LICENSING.md>`.
