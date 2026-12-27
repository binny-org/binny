DES
===

Binny provides calibrated tomographic redshift distributions from
the Dark Energy Survey (DES) Year 1 (Y1), Year 3 (Y3) and
Year 6 (Y6) cosmology data products.

The presets use the released lens and source distributions directly,
rather than approximating them with analytical redshift models.

Available presets
-----------------

.. list-table:: DES tomographic samples
   :header-rows: 1
   :widths: 15 30 15 25 15
   :class: binny-table compact-table

   * - Release
     - Lens sample
     - Lens bins
     - Source sample
     - Source bins
   * - Y1
     - redMaGiC
     - 5
     - Metacalibration
     - 4
   * - Y3
     - MagLim
     - 6
     - Metacalibration
     - 4
   * - Y6
     - MagLim++
     - 6
     - Metadetection
     - 4

All released tomographic distributions are retained.
Analysis-specific bin exclusions are distinct from the
available survey samples.

.. dropdown:: Show DES YAML preset
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/des_survey_specs.yaml
      :language: yaml
      :caption: DES survey configuration

Loading a preset
----------------

The DES presets use predefined tomography and preserve the native
redshift grid of each released sample.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       "des",
       year="y6",
       role="source",
       include_tomo_metadata=True,
       include_survey_metadata=True,
   )

   z = source.z
   bins = source.bins

The same interface supports ``year="y1"``, ``year="y3"`` and
``year="y6"``, with either ``role="lens"`` or ``role="source"``.

The released distributions are individually normalized without
additional photometric redshift convolution.

Data access and reproducibility
-------------------------------

The public downloader retrieves the original FITS products
and verifies their SHA-256 checksums.

.. code-block:: python

   from binny.surveys import download_des_data

   path = download_des_data(
       "y6",
       output_dir="data",
   )

All three products can also be downloaded from the command line:

.. code-block:: bash

   python -m binny.surveys.scripts.download_des \
       --release all --output-dir data

The nominal redshift distributions can be extracted using
the accompanying extraction script. This requires Astropy,
which is not needed for ordinary preset usage.

.. code-block:: bash

   python -m binny.surveys.scripts.extract_des_nz \
       data/y6/*.fits --output-dir data/y6

The extraction preserves the original redshift coordinates
and distribution values. Normalization is performed separately
when constructing the tomography.

Tomographic redshift distributions
----------------------------------

The following figure shows all 29 released DES tomographic
distributions across the three releases.

.. plot:: scripts/survey_examples/des/tomographic_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show DES plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/des/tomographic_distributions.py
      :language: python


Parent redshift distributions
-----------------------------

Access the reconstructed parent through ``source.nz``.

The reconstruction depends on the available population weights:

* Y1 and Y3: relative FITS ``NGAL`` weights, whose precise density
  conventions remain unverified.
* Y6 lenses: published galaxy counts rather than systematic-weight sums.
* Y6 sources: sum of the released curves, not a calibrated
  population-weighted parent.

The Y6 source shear-response-weighted populations are unavailable.
Moreover, bin-dependent SOMPZ calibration means that combining
tomographic distributions need not reproduce a directly calibrated
parent distribution (:cite:t:`yin2026`).

The Y3 source distributions retain negative samples in the first bin
as released. Signed curves cannot directly serve as sampling PDFs.

The figure compares unit-normalized parent distributions.
The dashed Y6 source curve represents the sum proxy.

.. plot:: scripts/survey_examples/des/parent_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show parent distribution plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/des/parent_distributions.py
      :language: python


Custom tomographic binning
--------------------------

Override the original binning configuration to construct new
tomographic selections from the reconstructed parent.

Deterministic binning
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   result = build_survey_tomography(
       "des",
       year="y3",
       role="source",
       overrides={
           "kind": "deterministic",
           "bins": {
               "scheme": "equipopulated",
               "n_bins": 5,
           },
       },
   )

The same interface supports equidistant bins and other supported
binning schemes. Explicit boundaries can instead be supplied
through ``bins.edges``.

Photometric binning
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   result = build_survey_tomography(
       "des",
       year="y3",
       role="source",
       overrides={
           "kind": "photoz",
           "bins": {
               "scheme": "equidistant",
               "n_bins": 5,
           },
           "uncertainties": {
               "scatter_scale": 0.05,
               "mean_offset": 0.0,
           },
       },
   )

The scatter parameter is illustrative, not an official DES calibration.

The figure compares three binning configurations, each containing
five tomographic bins. Setting ``normalize_bins=False`` preserves
their relative population weights. Consequently, equidistant bins
in sparsely populated redshift tails may be barely visible, whereas
equipopulated binning distributes the population approximately
equally across all five bins.

See :doc:`/theory/binning/binning_schemes` and
:doc:`/theory/binning/uncertainties/photoz` for the underlying models.

.. plot:: scripts/survey_examples/des/custom_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show custom tomography plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/des/custom_tomography.py
      :language: python


Supplying population weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Custom binning of Y6 source distributions requires either explicit
population weights for the original released bins or an
explicit parent redshift model.

.. code-block:: python

   def build_custom_y6(weights):
       return build_survey_tomography(
           "des",
           year="y6",
           role="source",
           overrides={
               "kind": "deterministic",
               "parent_bin_weights": weights,
               "bins": {
                   "scheme": "equipopulated",
                   "n_bins": 5,
               },
           },
       )

Supply one non-negative weight per original released bin, using
zero-based indices, with at least one positive weight.
These weights may also replace the default Y1 and Y3 weights.

Inspect the parent reconstruction provenance:

.. code-block:: python

   provenance = result.spec["sample_properties"]["parent_distribution"]

Alternatively, supply an explicit parent model through ``nz``,
without ``parent_bin_weights``.

Survey properties
-----------------

The observational metadata and its provenance are available
from the tomography specification.

.. code-block:: python

   properties = source.spec["sample_properties"]

   print(properties["provenance"])
   print(properties["catalogue_properties"])
   print(properties["analysis_footprint"])

Number density and shape noise
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Effective number density and ellipticity dispersion depend
on the adopted convention.

The Y6 source catalogue properties follow
:cite:t:`yamamoto2025`,
Table 3 and equations (11)--(14).

.. list-table:: Effective source catalogue properties
   :header-rows: 1
   :class: binny-table compact-table

   * - Release
     - Convention
     - Effective density (arcmin\ :sup:`-2`)
     - Per-component ellipticity dispersion
   * - Y3
     - :cite:t:`chang2013`
     - 5.32
     - 0.255
   * - Y3
     - :cite:t:`heymans2012`
     - 5.59
     - 0.261
   * - Y6
     - Chang et al. (2013)
     - 7.97
     - 0.270
   * - Y6
     - Heymans et al. (2012)
     - 8.22
     - 0.289

Use effective densities and ellipticity dispersions from the same
statistical convention. Catalogue-level statistics do not determine
individual tomographic-bin properties.

The metadata distinguishes between:

* ``released_number_density``: FITS ``NGAL`` values.
* ``released_ellipticity_dispersion``: FITS ``SIG_E`` values.
* ``published_shape_statistics``: sample-wide statistics.
* ``published_tomographic_statistics``: tomographic statistics.
* ``catalogue_properties``: full shape catalogue statistics.

Released FITS quantities retain their original precision, but their
statistical definitions remain unverified. Effective densities are
not raw galaxy counts or exact population weights.

For Y6, the tomographic statistics describe the cosmology sample,
whereas ``catalogue_properties`` describes the full shape catalogue.

Survey footprint
~~~~~~~~~~~~~~~~

The Y6 source shape catalogue covers 4422 square degrees.
The joint cosmology footprint covers 4031.04 square degrees,
as reported in
:cite:t:`rodriguezmonroy2026`,
Section 3.4 and Table 2.

These areas describe different selections and must not
be used interchangeably.

Analysis metadata
-----------------

The fiducial Y6 analysis excludes the second lens bin, but Binny
retains all six released bins. Analysis-specific cuts are applied
separately by the user.

Observational metadata and references
-------------------------------------

The observational properties included in the DES survey presets
are compiled from the published DES analyses and released FITS
data products. References are also recorded in the survey
configuration alongside the corresponding quantities.

DES Year 1
~~~~~~~~~~

* :cite:t:`elvinpoole2018`:
  redMaGiC sample selection, survey footprint, tomographic
  boundaries and galaxy population statistics.
* :cite:t:`troxel2018`:
  source sample selection, effective number density and
  per-component shape noise.

DES Year 3
~~~~~~~~~~

* :cite:t:`amon2022`:
  tomographic source population statistics and shape noise.
* :cite:t:`porredon2022`:
  MagLim cosmology analysis, survey footprint and galaxy
  sample properties.
* :cite:t:`giannini2023`:
  MagLim tomographic selection and per-bin population statistics.

DES Year 6
~~~~~~~~~~

* :cite:t:`giannini2026_ggl`:
  shear-response-weighted source population statistics.
* :cite:t:`giannini2026_redshifts`:
  MagLim++ lens sample selection and redshift calibration.
* :cite:t:`weaverdyck2026`:
  lens galaxy population statistics used for the count-weighted
  parent reconstruction.
* Rodríguez-Monroy et al. (2026):
  joint cosmology analysis footprint.
* Yamamoto et al. (2025):
  source shape catalogue properties, effective number density
  and shape noise conventions, including the comparison with Y3.
* Yin et al. (2026):
  source sample selection, population statistics, redshift
  calibration and shear-response weighting.

Derived quantities
~~~~~~~~~~~~~~~~~~

Sky fractions and raw angular number densities are calculated
from the corresponding survey areas and galaxy counts.
Effective number densities and shape noise values are retained
with their published definitions.

The released tomographic redshift distributions and available
FITS header quantities are extracted directly from the data
products rather than reconstructed from published figures
or rounded tabulated values.

Data provenance and licensing
-----------------------------

The DES distributions originate from the public Y1, Y3 and Y6
cosmology data products of the Dark Energy Survey Collaboration.
The Y6 product is obtained through the CosmoSIS Standard Library
:cite:p:`zuntz2015`.
Explicit redistribution permission has not been independently
verified.

* :download:`Detailed data provenance <../../../src/binny/surveys/data/des/README.md>`.
* :download:`Data licensing and redistribution <../../../src/binny/surveys/data/des/LICENSING.md>`.
* :download:`Required acknowledgments <../../../src/binny/surveys/data/des/ACKNOWLEDGMENTS.md>`.
