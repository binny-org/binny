Euclid survey
=============

Binny provides analytical Euclid forecast configurations and
predefined redshift distributions from publicly available Euclid
simulation benchmarks.

The simulation-based presets are derived from data products associated
with Cosmology Likelihood for Observables in Euclid (CLOE),
``cloelib`` and ``cloelike``. For related Euclid galaxy mock
catalogue methodology, see :cite:t:`euclid2025_flagship`.

Available presets
-----------------

.. list-table:: Available Euclid galaxy samples.
   :header-rows: 1
   :class: binny-table compact-table

   * - Year
     - Role
     - Selection
     - Bins
     - Origin
   * - ``nominal``
     - Source
     - Photometric
     - 10
     - Analytical forecast
   * - ``nominal``
     - Lens
     - Spectroscopic
     - 4
     - Analytical forecast
   * - ``dr1_like``
     - Source
     - Photometric
     - 6
     - Simulation benchmark
   * - ``dr3_like``
     - Source
     - Photometric
     - 13
     - CLOE simulation
   * - ``dr3_like``
     - Lens
     - Photometric
     - 13
     - CLOE simulation

The ``dr1_like`` and ``dr3_like`` identifiers describe simulation
benchmark configurations, not observational Euclid data releases.

The 13-bin configuration uses the same photometric galaxy sample
for cosmic shear and photometric galaxy clustering, following the
CLOE baseline configuration.

The nominal spectroscopic lens sample is an analytical model of
the H-alpha galaxy population. It is not constructed from measured
Euclid spectroscopic redshifts.

.. dropdown:: Show Euclid YAML configuration
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../src/binny/surveys/configs/euclid_survey_specs.yaml
      :language: yaml


Loading a preset
----------------

The survey identifier is ``euclid``. The desired configuration is
selected using the ``year`` and ``role`` arguments.

.. code-block:: python

   from binny.surveys import build_survey_tomography

   source = build_survey_tomography(
       "euclid",
       year="dr3_like",
       role="source",
   )

   lens = build_survey_tomography(
       "euclid",
       year="nominal",
       role="lens",
   )


Tomographic redshift distributions
----------------------------------

Source tomography
~~~~~~~~~~~~~~~~~

The nominal forecast uses analytical photo-z modelling.
For simulation benchmarks, Binny preserves the native redshift
grids and stored distributions, with individual normalization
for the displayed curves.

.. plot:: scripts/survey_examples/euclid/source_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show source tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/euclid/source_tomography.py
      :language: python


Lens tomography
~~~~~~~~~~~~~~~

The nominal lens forecast uses four spectroscopic bins over
``0.9 <= z <= 1.8``. The DR3-like lens preset uses the same
13 photometric bins as the corresponding source sample.

.. plot:: scripts/survey_examples/euclid/lens_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show lens tomography code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/euclid/lens_tomography.py
      :language: python


Custom tomographic binning
--------------------------

Custom source tomography
~~~~~~~~~~~~~~~~~~~~~~~~

Use ``overrides`` to change the nominal source binning:

.. code-block:: python

   custom = build_survey_tomography(
       "euclid",
       year="nominal",
       role="source",
       overrides={
           "bins": {
               "scheme": "equipopulated",
               "n_bins": 5,
           },
           "normalize_bins": False,
       },
   )

For DR3-like tomography, Binny reconstructs the parent using
the supplied per-bin galaxy surface densities. Set
``kind="deterministic"`` to subdivide this parent in true redshift.
This does not reconstruct the original photometric assignment model.

See :doc:`/theory/binning/binning_schemes` for available schemes.

.. plot:: scripts/survey_examples/euclid/custom_source_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show custom source binning code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/euclid/custom_source_tomography.py
      :language: python


Supplying source population weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The DR1-like benchmark lacks calibrated population weights.
Its stored histogram amplitudes are not physical number densities.

Supply ``parent_bin_weights`` or an independent parent distribution
for population-weighted custom tomography. The following example
uses illustrative equal weights.

.. dropdown:: Show custom DR1-like source binning
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      from binny.surveys import build_survey_tomography

      reference = build_survey_tomography(
          "euclid",
          year="dr1_like",
          role="source",
      )

      weights = {
          i: 1.0 for i in reference.bins
      }

      result = build_survey_tomography(
          "euclid",
          year="dr1_like",
          role="source",
          overrides={
              "kind": "deterministic",
              "parent_bin_weights": weights,
              "bins": {
                  "scheme": "equipopulated",
                  "n_bins": 5,
              },
              "normalize_bins": False,
          },
      )

These assumed weights are not released Euclid calibration data.

Custom lens tomography
~~~~~~~~~~~~~~~~~~~~~~

The nominal lens forecast supports alternative spectroscopic
boundaries. DR3-like lenses support deterministic binning of
the reconstructed parent.

Published spectroscopic densities, biases and volumes correspond
to the original reference bins and cannot automatically be
assigned to custom bins.

.. plot:: scripts/survey_examples/euclid/custom_lens_tomography.py
   :include-source: False
   :width: 900

.. dropdown:: Show custom lens binning code
   :icon: code
   :animate: fade-in-slide-down

   .. literalinclude:: ../../scripts/survey_examples/euclid/custom_lens_tomography.py
      :language: python


Survey properties
-----------------

Photometric galaxy populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Galaxy surface densities.
   :header-rows: 1
   :class: binny-table compact-table

   * - Configuration
     - Surface density (arcmin⁻²)
     - Origin
   * - Nominal source
     - 30.0
     - Analytical forecast
   * - DR1-like source
     - Not provided
     - Simulation benchmark
   * - DR3-like source
     - 24.27646
     - CLOE
   * - DR3-like lens
     - 24.27646
     - CLOE shared photometric sample

The DR3-like source and lens configurations describe the same
galaxy population. Their surface densities must therefore
not be added together.

The nominal forecast assumes a survey area of 15,000 square degrees.
This nominal area is not a measurement of an observational
Euclid release footprint.


Spectroscopic galaxy populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table:: Nominal spectroscopic forecast parameters.
   :header-rows: 1
   :class: binny-table compact-table

   * - Redshift interval
     - Comoving density (:math:`h^3\,\mathrm{Mpc}^{-3}`)
     - Galaxy bias
   * - 0.9–1.1
     - :math:`6.86\times10^{-4}`
     - 1.46
   * - 1.1–1.3
     - :math:`5.58\times10^{-4}`
     - 1.61
   * - 1.3–1.5
     - :math:`4.21\times10^{-4}`
     - 1.75
   * - 1.5–1.8
     - :math:`2.61\times10^{-4}`
     - 1.90

The nominal spectroscopic forecast assumes a redshift
uncertainty of 0.001(1+z).

Access the supplied reference population statistics as follows:

.. dropdown:: Show population statistics code
   :icon: code
   :animate: fade-in-slide-down

   .. code-block:: python

      from binny.surveys import (
          build_survey_tomography,
          survey_population_stats,
      )

      lens = build_survey_tomography(
          "euclid",
          role="lens",
          year="nominal",
          include_tomo_metadata=True,
      )

      population = survey_population_stats(lens)

      print(population["comoving_density_per_bin"])

These densities are supplied reference values rather than
quantities inferred from the analytical redshift distributions.

References
----------

* Euclid preparation: VII. Forecast validation for Euclid cosmological probes :cite:p:`euclid2020_forecasts`.
* CLOE: Theoretical recipe :cite:p:`euclid2026_cloe1`.
* CLOE: Code implementation :cite:p:`euclid2026_cloe2`.
* CLOE: Inference and forecasts :cite:p:`euclid2026_cloe3`.
* `CLOE repository
  <https://github.com/cloe-org/cloe>`_.
* `cloelib repository
  <https://github.com/cloe-org/cloelib>`_.
* `cloelike repository
  <https://github.com/cloe-org/cloelike>`_.

Data provenance and licensing
-----------------------------

The Euclid simulation benchmarks originate from public CLOE,
cloelib and cloelike research data products
:cite:p:`cloe_data2023,cloe_profiling2026`. The original data
are licensed under CC BY 4.0. These benchmarks are not
observational Euclid data releases.

* :download:`Detailed data provenance <../../../src/binny/surveys/data/euclid/README.md>`.
* :download:`Data licensing and redistribution <../../../src/binny/surveys/data/euclid/LICENSING.md>`.
