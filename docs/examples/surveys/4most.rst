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

Redshift models and forecast assumptions
----------------------------------------

The BG magnitude-dependent Smail distributions use the published
fits from Table 2 of :cite:t:`bandi2026`.
Binny constructs the combined BG parent using relative DESI DR1
proxy counts from Table 3, covering the five fitted magnitude intervals.

For LRGs, Binny adopts a volume-limited parent over
``0.4 <= z <= 1.0``. This is an approximation rather than a
published redshift-distribution fit.

The photometric LRG configuration uses an effective Gaussian scatter
derived by averaging the published redshift-equivalent velocity-smearing
values. The original bin-dependent values are retained in the metadata.
This is not an independently calibrated conditional photo-z model.

Spectroscopic forecast boundaries follow :cite:t:`verdier2025`:

* BG: ``[0.1, 0.2, 0.3, 0.4]``.
* LRG: ``[0.4, 0.6, 0.8, 1.0]``.

The photometric LRG configuration uses six estimated-redshift bins
between 0.4 and 1.0, following Bandi et al. (2026).

See :doc:`/theory/nz/parent_nz` and
:doc:`/theory/binning/uncertainties/photoz` for the underlying models.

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

.. plot:: scripts/survey_examples/4most/tomographic_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/4most/tomographic_distributions.py
      :language: python


Parent redshift distributions
-----------------------------

Magnitude-dependent bright galaxy distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following figure compares all five published
magnitude-dependent BG distributions. The combined
population-weighted distribution is shown separately
as a dashed black curve.

All curves are normalized to unit integral.

.. plot:: scripts/survey_examples/4most/magnitude_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show magnitude-dependent distribution code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/4most/magnitude_distributions.py
      :language: python


Combined BG and LRG populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The two analytical parent distributions are compared below.

.. plot:: scripts/survey_examples/4most/parent_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show parent distribution code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/4most/parent_distributions.py
      :language: python


Custom tomographic binning
--------------------------

Use ``overrides`` to construct alternative tomographic selections.

.. code-block:: python

   custom = build_survey_tomography(
       "4most",
       role="lens",
       scenario="target",
       sample="crs_lrg",
       overrides={
           "kind": "deterministic",
           "bins": {
               "scheme": "equipopulated",
               "n_bins": 5,
               "range": [0.4, 1.0],
           },
           "normalize_bins": False,
       },
   )

Equidistant and equipopulated bins
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``normalize_bins=False``, the individual distributions
retain their relative population contributions.

.. plot:: scripts/survey_examples/4most/custom_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show custom tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/4most/custom_tomography.py
      :language: python


Binning in redshift and comoving distance
-----------------------------------------

The following example compares redshift and comoving-distance
binning using the cosmology stored in the LRG configuration.

See :doc:`/theory/binning/binning_schemes` for the binning methods.

.. plot:: scripts/survey_examples/4most/distance_binning.py
   :include-source: False
   :width: 900

.. dropdown:: Show redshift and comoving-distance binning code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/4most/distance_binning.py
      :language: python


The custom bin counts are illustrative and do not represent
official 4MOST analysis configurations.

Survey properties
-----------------

Inspect the metadata of the forecast tomography constructed above:

.. code-block:: python

   pprint(result.spec["sample_properties"])
   pprint(result.survey_metadata)

Spectroscopic completeness
~~~~~~~~~~~~~~~~~~~~~~~~~~

The five-year spectroscopic completeness assumptions
follow the survey simulations reported by Verdier et al. (2025).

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

References
----------

* `4MOST official website <https://www.4most.eu/>`_.
* `CRS clustering analysis repository
  <https://github.com/BehnoodBandi/crs_clustering>`_.

Data provenance and licensing
-----------------------------

The presets use published analytical parameters, proxy population
counts and forecast assumptions. Binny-specific approximations are
described above.

No original survey catalogues, digitized distributions or
external clustering data products are redistributed.
