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
bins in the v28 and Khek24 configurations. The Khek24 tomography :cite:p:`khek2024`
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

The original SPHEREx forecast :cite:p:`dore2014` and the v28 forecast
specifications :cite:p:`spherex_v28` divide galaxies into five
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

Following the v28 forecast specifications,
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

The PowerFull implementation :cite:p:`lukens2026` was consulted to verify the
Gaussian redshift assignment, observed-redshift binning and
population normalization conventions.

The original PowerFull HDF5 calibration was unavailable.
Consequently, the smooth parent distributions are independent
reconstructions rather than exact reproductions of that calibration.

Parent redshift distributions
-----------------------------

Binny converts the forecast comoving densities into angular
redshift distributions using the differential comoving volume.
The original densities are converted from
:math:`h^3\,\mathrm{Mpc}^{-3}` to :math:`\mathrm{Mpc}^{-3}`.

The v28 reconstruction assumes constant comoving density within
each native interval. The Khek24 and PowerFull configurations
use cubic interpolation in log density at the interval midpoints,
with bounded linear extrapolation in log density.

The figure compares normalized and absolute angular distributions,
with the native v28 reconstructions shown in the insets.

.. plot:: scripts/survey_examples/spherex/parent_distributions.py
   :include-source: False
   :width: 900

.. dropdown:: Show parent distribution plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/spherex/parent_distributions.py
      :language: python


Comoving number densities
~~~~~~~~~~~~~~~~~~~~~~~~~

The native and reconstructed comoving densities are shown below.
A logarithmic density axis illustrates the large dynamic range
of the forecast populations.

.. plot:: scripts/survey_examples/spherex/comoving_densities.py
   :include-source: False
   :width: 900

.. dropdown:: Show comoving density plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/spherex/comoving_densities.py
      :language: python


Tomographic redshift distributions
----------------------------------

Native forecast tomography
~~~~~~~~~~~~~~~~~~~~~~~~~~

The native forecast intervals define the observed-redshift
boundaries for each precision population.

.. plot:: scripts/survey_examples/spherex/native_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show native tomography plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/spherex/native_tomography.py
      :language: python


PowerFull tomography
~~~~~~~~~~~~~~~~~~~~

Following Lukens et al. (2026), the PowerFull configuration uses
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

.. plot:: scripts/survey_examples/spherex/powerfull_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show PowerFull tomography plotting code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/spherex/powerfull_tomography.py
      :language: python


Custom tomographic binning
--------------------------

Use ``overrides`` to construct alternative tomographic bins:

.. code-block:: python

   custom = build_survey_tomography(
       "spherex",
       role="lens",
       scenario="powerfull26",
       sample="sample_3",
       overrides={
           "kind": "deterministic",
           "uncertainties": None,
           "bins": {
               "scheme": "equal_number",
               "range": [0.05, 4.6],
               "n_bins": 5,
           },
           "normalize_bins": False,
       },
   )

These deterministic selections operate in true redshift,
without redshift measurement uncertainties.

The figure compares equidistant and equipopulated binning in
redshift and comoving distance using the reference cosmology.

See :doc:`/theory/binning/binning_schemes` for available methods.

.. plot:: scripts/survey_examples/spherex/custom_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show custom redshift and distance binning code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/spherex/custom_tomography.py
      :language: python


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
Doré et al. (2014). The remaining footprints follow
Khek et al. (2024) and Lukens et al. (2026), respectively.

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

Additional resources
--------------------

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
